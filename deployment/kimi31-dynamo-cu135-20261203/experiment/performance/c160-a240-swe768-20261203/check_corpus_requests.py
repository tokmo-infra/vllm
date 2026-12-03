# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check actual sealed SWE bodies through the benchmark's native request builder."""

import asyncio
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import benchmark_dynamo as adapter
import compact_benchmark
from perf_benchmark.pipeline.contracts.executor import AttemptInput
from perf_benchmark.pipeline.preparation.cache import PreparedCache
from perf_benchmark.pipeline.preparation.payloads import BlobStore
from perf_benchmark.pipeline.preparation.streaming import (
    PreparedCorpus,
    _decode_session_plans,
)
from perf_benchmark.plugins.executor.openai_chat import OpenAIChatExecutor, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


async def main():
    receipt = json.loads((ROOT / "validation/prepared-corpus.json").read_text())
    path = Path(receipt["prepared_path"])
    raw = (path / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == receipt["prepared_manifest_sha256"]
    cache = PreparedCache()
    cache.path, cache.identity = path, json.loads(raw)["identity"]
    payloads = BlobStore()
    batches, _ = cache.load(payloads, "wire-check")
    payloads.seal()
    corpus = PreparedCorpus(payloads, _decode_session_plans(batches))
    sessions = corpus.materialize_sessions(SimpleNamespace(id="wire-check"))
    config = json.loads((HERE / "benchmark.yaml").read_text())
    settings = validate(config["pipeline"]["executor"]["settings"])
    settings["_trial_id"] = "wire-check-" + str(time.time_ns())
    executor = OpenAIChatExecutor(settings)
    compact_benchmark.install_snapshot_fastpath()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    report = {
        "passed": False,
        "requests": [],
        "started_at": time.time(),
        "source_sha256": {
            name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in (
                "benchmark.yaml",
                "compact_benchmark.py",
                "benchmark_dynamo.py",
            )
        },
    }
    destination = ROOT / "validation/corpus-requests.json"
    assert not destination.exists()
    for session_index, turn_index in ((0, 0), (0, 3), (767, 0)):
        session = sessions[session_index]
        value = AttemptInput.capture(
            session, session.turns[turn_index], {}, attempt=1, payloads=payloads
        )
        spec = adapter.build_request(executor, value, settings)
        body = await spec.build_body(spec)
        try:
            raw = b"".join(body.segments)
        finally:
            body.release()
        fields = json.loads(raw)
        assert not {"session_id", "session_params"} & fields.keys()
        assert fields["tools"] and fields["messages"]
        request = urllib.request.Request(spec.url, data=raw, headers=spec.headers)
        started = time.time()
        try:
            with opener.open(request, timeout=300) as response:
                data = response.read()
        except urllib.error.HTTPError as error:
            report["failure"] = {"status": error.code, "body": error.read().decode()}
            destination.write_text(json.dumps(report, indent=2) + "\n")
            raise
        assert b"data: [DONE]" in data
        events = [
            json.loads(line[6:])
            for line in data.splitlines()
            if line.startswith(b"data: ") and line != b"data: [DONE]"
        ]
        assert not any("error" in event for event in events)
        usage = [event["usage"] for event in events if event.get("usage")][-1]
        report["requests"].append(
            {
                "session_index": session_index,
                "turn_index": turn_index,
                "body_sha256": hashlib.sha256(raw).hexdigest(),
                "fields": sorted(fields),
                "body_bytes": len(raw),
                "seconds": time.time() - started,
                "usage": usage,
            }
        )
        destination.write_text(json.dumps(report, indent=2) + "\n")
    report.update(passed=True, checked_at=time.time())
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    await corpus.close()


if __name__ == "__main__":
    asyncio.run(main())
