# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate session boundaries with the pinned client's real request builder."""

import json
from types import SimpleNamespace

import benchmark_dynamo as adapter
from perf_benchmark.plugins.executor.openai_chat import OpenAIChatExecutor, validate

settings = validate(
    {
        "base_url": "http://11.5.0.92:39620",
        "model": "kimi-k3.1-pro",
        "cache_salt_enabled": True,
        "stream": True,
        "max_tokens": 2048,
        "extra_body": {"temperature": 1.0, "reasoning_effort": "max"},
        "extra_headers": {"Authorization": "Bearer EMPTY"},
    }
)
settings["_trial_id"] = "verification-trial"
executor = OpenAIChatExecutor(settings)


def request(session="session-a", ordinal=0, turn=0, cycle=0, warmup=False, trial=None):
    value = SimpleNamespace(
        session=SimpleNamespace(
            id=session, ordinal=ordinal, metadata={"cycle": cycle, "warmup": warmup}
        ),
        turn=SimpleNamespace(
            input_kind="chat",
            requested_output_tokens=None,
            metadata={},
            ordinal=turn,
            extra_headers_payload_ref=None,
        ),
    )
    current = {**settings, "_trial_id": trial or settings["_trial_id"]}
    original = adapter._original_build_request(executor, value, current)
    adapted = adapter.build_request(executor, value, current)
    assert original.parameters == adapted.parameters, "Request body parameters changed"
    assert original.url == adapted.url and original.method == adapted.method
    assert {
        k: v for k, v in adapted.headers.items() if k != "X-Dynamo-Session-ID"
    } == original.headers
    return adapted.headers["X-Dynamo-Session-ID"], adapted.parameters["cache_salt"]


first, salt = request()
assert request(turn=7) == (first, salt), "Turns in one session must share identity"
other, other_salt = request(session="session-b", ordinal=1)
assert other != first and other_salt == salt, (
    "Existing trial-wide cache salt must not bind unrelated sessions"
)
identities = {
    first,
    other,
    request(cycle=1)[0],
    request(warmup=True)[0],
    request(trial="another-trial")[0],
}
assert len(identities) == 5, (
    "Session, warmup, replay cycle and trial boundaries must be distinct"
)
print(
    json.dumps(
        {
            "passed": True,
            "same_session_stable": True,
            "different_sessions_distinct": True,
            "warmup_cycle_trial_separated": True,
            "request_parameters_unchanged": True,
            "cache_salt_unchanged": True,
            "existing_headers_preserved": True,
            "inference_requests": 0,
        }
    )
)
