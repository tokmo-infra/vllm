# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise text, SSE, tool history and cold/warm PD requests on the experiment."""

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch  # noqa: E402

BASE = "http://11.5.0.92:39620"
DEST = ROOT / "validation/service"
CACHE_SALT = f"k31-dynamo-20261203-acceptance-{time.time_ns()}"


def request(name, messages, *, stream=False, expect_tool=False, **extra):
    body = {
        "model": "kimi-k3.1-pro",
        "messages": messages,
        "max_tokens": 128,
        "temperature": 1.0,
        "reasoning_effort": "max",
        "chat_template_kwargs": {
            "thinking": True,
            "enable_thinking": True,
            "thinking_effort": "max",
        },
        "cache_salt": CACHE_SALT,
        "stream": stream,
        **extra,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    (DEST / f"{name}-request.json").write_text(json.dumps(body, ensure_ascii=False))
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Dynamo-Session-ID": "accept-" + name,
        },
    )
    started = time.time()
    with launch.HTTP.open(req, timeout=300) as response:
        data = response.read()
    (DEST / f"{name}-response.txt").write_bytes(data)
    if stream:
        assert b"data: [DONE]" in data
        events = [
            json.loads(line[6:])
            for line in data.splitlines()
            if line.startswith(b"data: ") and line != b"data: [DONE]"
        ]
        assert all("error" not in event for event in events), events
        usages = [event["usage"] for event in events if event.get("usage")]
        assert usages, "Missing final stream usage"
        usage = usages[-1]
        assert any(event.get("choices") for event in events)
        if expect_tool:
            choices = [
                choice for event in events for choice in event.get("choices", [])
            ]
            assert any(choice.get("delta", {}).get("tool_calls") for choice in choices)
            assert any(
                choice.get("finish_reason") == "tool_calls" for choice in choices
            )
    else:
        value = json.loads(data)
        assert value.get("choices"), value
        usage = value["usage"]
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0, usage
    return {"name": name, "seconds": time.time() - started, "usage": usage}


def main():
    launch.require_node("92")
    launch.verify_store()
    launch.verify_workers()
    launch.verify_discovery()
    DEST.mkdir(parents=True, exist_ok=True)
    receipt = ROOT / "validation/service-acceptance.json"
    assert not receipt.exists(), "Keep the previous acceptance receipt"
    report = {"passed": False, "base": BASE, "started_at": time.time(), "requests": []}
    cases = [
        ("short", [{"role": "user", "content": "What is 2 + 2? Reply briefly."}], {}),
        (
            "stream",
            [{"role": "user", "content": "Count from one to five."}],
            {"stream": True},
        ),
        (
            "tool-history",
            [
                {"role": "user", "content": "Check the test result."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_test",
                            "type": "function",
                            "function": {"name": "run_tests", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_test",
                    "content": "All 3 tests passed.",
                },
                {"role": "user", "content": "Summarize the result in one sentence."},
            ],
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "description": "Run tests",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ]
            },
        ),
    ]
    cases.append(
        (
            "tool-call",
            [
                {
                    "role": "user",
                    "content": (
                        "Run the tests now by calling run_tests once. "
                        "Do not answer with prose."
                    ),
                }
            ],
            {
                "tools": cases[-1][2]["tools"],
                "stream": True,
                "expect_tool": True,
                "max_tokens": 512,
            },
        )
    )
    for name, messages, options in cases:
        report["requests"].append(request(name, messages, **options))
        receipt.write_text(json.dumps(report, indent=2) + "\n")
    messages = [
        {
            "role": "user",
            "content": (
                "Read this test fixture.\n"
                + "Cache validation line abcdefghijklmnopqrstuvwxyz 0123456789.\n"
                * 2048
                + "\nReply with a brief confirmation."
            ),
        }
    ]
    report["requests"].append(request("long-cold", messages, max_tokens=32))
    assert (
        report["requests"][-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    )
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    for node, port in (("92", 39580), ("93", 39581)):
        req = urllib.request.Request(
            f"http://11.5.0.{node}:{port}/reset_prefix_cache?reset_running_requests=false&reset_external=false",
            data=b"",
            method="POST",
        )
        deadline = time.monotonic() + 150
        while True:
            with launch.HTTP.open(req, timeout=150) as response:
                result = json.load(response)
            if result.get("success") is True:
                break
            assert time.monotonic() < deadline, result
            time.sleep(2)
    (DEST / "prefill-before-warm.prom").write_bytes(
        launch.http("http://11.5.0.92:39580/metrics")
    )
    report["requests"].append(request("long-store-warm", messages, max_tokens=32))
    (DEST / "prefill-after-warm.prom").write_bytes(
        launch.http("http://11.5.0.92:39580/metrics")
    )
    before = (DEST / "prefill-before-warm.prom").read_text()
    after = (DEST / "prefill-after-warm.prom").read_text()
    pattern = (
        r"^vllm:prompt_tokens_by_source_total\{[^\n]*"
        r'source="external_kv_transfer"[^\n]*\} (\S+)$'
    )
    external = float(re.search(pattern, after, re.MULTILINE)[1]) - float(
        re.search(pattern, before, re.MULTILINE)[1]
    )
    warm = report["requests"][-1]["usage"]
    cached = warm.get("prompt_tokens_details", {}).get("cached_tokens")
    assert external > 0 and cached == external, (external, cached)
    report["store_reload"] = {
        "external_tokens": external,
        "usage_cached_tokens": cached,
        "gpu_cache_reset": True,
    }
    report.update(passed=True, checked_at=time.time(), rank_denominator=16)
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
