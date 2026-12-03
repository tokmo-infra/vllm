# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment-only header adapter around the unchanged, pinned SWE client."""

import hashlib
import json

import compact_benchmark
from perf_benchmark.plugins.executor.openai_chat import OpenAIChatExecutor

_original_build_request = OpenAIChatExecutor.build_request


def build_request(self, value, settings):
    spec = _original_build_request(self, value, settings)
    assert spec.url == "http://11.5.0.92:39620/v1/chat/completions", spec.url
    assert not any(key.lower() == "x-dynamo-session-id" for key in spec.headers), (
        "Session header already supplied"
    )
    salt = spec.parameters.get("cache_salt")
    assert isinstance(salt, str) and salt, (
        "This adapter requires the existing run/cycle cache salt"
    )
    # The original cache salt is per trial/phase/cycle, not per conversation.
    # Include the real session identity; never bind all sessions to one worker.
    identity = json.dumps(
        [salt, value.session.id, value.session.ordinal], separators=(",", ":")
    ).encode()
    spec.headers = {
        **spec.headers,
        "X-Dynamo-Session-ID": "swe-" + hashlib.sha256(identity).hexdigest(),
    }
    return spec


def install():
    OpenAIChatExecutor.build_request = build_request


if __name__ == "__main__":
    install()
    compact_benchmark.main()
