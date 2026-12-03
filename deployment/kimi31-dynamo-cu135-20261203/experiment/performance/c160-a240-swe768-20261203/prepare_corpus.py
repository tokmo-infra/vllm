# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare the pinned SWE768 corpus without creating an inference executor."""

import asyncio
import hashlib
import json
import time
from pathlib import Path

import compact_benchmark  # noqa: F401
from perf_benchmark.app.config import load_config
from perf_benchmark.core.logging import configure_logging, shutdown_logging
from perf_benchmark.core.models import Run
from perf_benchmark.pipeline.context import RunContext
from perf_benchmark.pipeline.coordinator import _StageLifecycle
from perf_benchmark.pipeline.hooks import HookContext, HookRegistry
from perf_benchmark.pipeline.preparation.cache import PreparedCache
from perf_benchmark.pipeline.preparation.payloads import BlobStore
from perf_benchmark.pipeline.preparation.streaming import PreparedCorpus
from perf_benchmark.plugins import create_registry
from perf_benchmark.runtime.cancellation import CancellationToken
from perf_benchmark.runtime.events import EventDispatcher

HERE = Path(__file__).resolve().parent


async def main():
    config, base = load_config(HERE / "benchmark.yaml")
    lock = json.loads((HERE / "dataset-lock.json").read_text())
    configure_logging(config.get("logging"))
    run = Run(name=config["name"] + "-prepare")
    dispatcher = EventDispatcher(
        run, HookRegistry(), {}, HookContext(run.id, run.name, base)
    )
    payloads = BlobStore()
    ctx = RunContext(
        create_registry().bind_pipeline(config["pipeline"]),
        base,
        dispatcher,
        CancellationToken(),
        payloads,
        seed=config["seed"],
    )
    corpus = PreparedCorpus(payloads)
    try:
        cache = await asyncio.to_thread(PreparedCache.open, ctx)
        try:
            path, identity = cache.path, cache.identity
            assert identity["source_sha256"] == lock["sha256"]
            assert identity["source_stat"]["bytes"] == lock["bytes"]
        finally:
            cache.close()
        run.prepare()
        await corpus.prepare(run, ctx, _StageLifecycle(ctx, run.measurements.stages))
        assert corpus.session_count == lock["sessions"] == 768
        assert corpus.turn_count == lock["turns"] == 67716
        manifest = path / "manifest.json"
        assert json.loads(manifest.read_text())["identity"] == identity
        receipt = {
            **lock,
            "prepared_key": path.name,
            "prepared_manifest_sha256": hashlib.sha256(
                manifest.read_bytes()
            ).hexdigest(),
            "prepared_path": str(path),
            "status": "verified",
            "checked_at": time.time(),
            "inference_requests": 0,
        }
        target = HERE.parents[1] / "validation/prepared-corpus.json"
        target.write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)
    finally:
        await corpus.close()
        await dispatcher.close()
        shutdown_logging()


if __name__ == "__main__":
    asyncio.run(main())
