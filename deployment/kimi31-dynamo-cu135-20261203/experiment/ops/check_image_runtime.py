#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the pinned image's CLI/imports in a disposable CPU-only container.

Defaults to dry-run. --execute requires an already imported image, saves a
receipt, and never starts an engine, allocates GPUs, or sends inference.
"""

import argparse
import importlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch  # noqa: E402


def check_scheduler_handoff(engine_args):
    from vllm import SamplingParams
    from vllm.config import (
        CacheConfig,
        KVTransferConfig,
        ParallelConfig,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (  # noqa: E501
        MooncakeConnector,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request, RequestStatus

    kv = engine_args.kv_transfer_config
    if kv.kv_connector == "MultiConnector":
        kv = KVTransferConfig(**kv.kv_connector_extra_config["connectors"][0])
    launch.require(kv.kv_connector == "MooncakeConnector", "Unexpected PD connector")
    # Only the scheduler is exercised; a CPU engine requires a separate build.
    config = SimpleNamespace(
        model_config=None,
        cache_config=CacheConfig(block_size=32),
        kv_transfer_config=kv,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
    )
    # Probe the connector's GPU parallelism without constructing a model runner.
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=engine_args.tensor_parallel_size,
        decode_context_parallel_size=engine_args.decode_context_parallel_size,
    )
    connector = MooncakeConnector(
        config, KVConnectorRole.SCHEDULER, KVCacheConfig(0, [], [])
    )
    result = {"role": kv.kv_role, "tp": 8, "dcp": 8, "constructor": "passed"}
    if kv.kv_role == "kv_producer":
        request = Request(
            "handoff-check",
            [1, 2, 3],
            SamplingParams(
                max_tokens=1,
                extra_args={"kv_transfer_params": {"do_remote_decode": True}},
            ),
            None,
        )
        connector.on_new_request(request)
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        delayed, params = connector.request_finished_all_groups(request, ())
        launch.require(
            not delayed
            and params["transfer_id"] == request.kv_transfer_params["transfer_id"]
            and params["remote_engine_id"] == connector.engine_id
            and params["remote_bootstrap_addr"] == "http://11.5.0.92:49600"
            and params["do_remote_prefill"]
            and not params["do_remote_decode"],
            "Mooncake scheduler did not return a usable handoff",
        )
        result["request_handoff"] = "passed"
    return result


def inside(node):
    command = launch.worker_command(node)
    args = command[command.index("/launch/engine-entrypoint.sh") + 1 :]
    separator = args.index("--")
    native = subprocess.run(
        ["vllm-rs", *args[:separator], "--help"],
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed = parser.parse_args(
        [
            *args[separator + 1 :],
            "--model",
            "/model",
            "--max-model-len",
            "1048576",
            "--data-parallel-size",
            "1",
        ]
    )
    engine_args = AsyncEngineArgs.from_cli_args(parsed)
    launch.require(
        engine_args.tensor_parallel_size == 8
        and engine_args.decode_context_parallel_size == 8,
        "Parsed parallelism differs from TP8/DCP8",
    )
    scheduler_check = check_scheduler_handoff(engine_args)
    imported = []
    for name in ("mooncake.engine", "mooncake.store", "torch", "triton"):
        importlib.import_module(name)
        imported.append(name)
    versions = {}
    for name in ("vllm", "torch", "triton", "nixl", "mooncake-transfer-engine"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "distribution name not found; import checked separately"
    # Uses the same offline wheel installation path as real control-plane roles.
    control_help = {}
    for module in ("dynamo.frontend", "dynamo.vllm.sidecar"):
        result = subprocess.run(
            ["bash", "/launch/dynamo-entrypoint.sh", "-m", module, "--help"],
            text=True,
            capture_output=True,
            check=True,
            timeout=240,
        )
        control_help[module] = result.stdout
    print(
        json.dumps(
            {
                "status": "passed",
                "node": node,
                "scope": "native CLI, engine argument parsing, Mooncake scheduler "
                "construction/handoff, imports, Dynamo CLI",
                "scheduler_check": scheduler_check,
                "versions": versions,
                "imports": imported,
                "ptxas": os.environ["TRITON_PTXAS_BLACKWELL_PATH"],
                "native_help": native.stdout,
                "control_help": control_help,
                "gpu_validation": "not_run",
                "mooncake_rdma_transport": "not_run",
                "grpc_interoperability": "not_run",
            },
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", choices=launch.NODES)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        inside(args.node)
        return
    image = launch.worker_image_ref(args.node)
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--platform",
        "linux/amd64",
        "--runtime",
        "runc",
        "--network",
        "none",
        "--ipc",
        "private",
        "--env",
        "NVIDIA_VISIBLE_DEVICES=void",
        "--env",
        "VLLM_TARGET_DEVICE=cpu",
        "--mount",
        f"type=bind,src={ROOT},dst=/launch,readonly",
        "--workdir",
        "/launch",
    ]
    worker = launch.worker_command(args.node)
    for i, item in enumerate(worker):
        if (
            item == "--env"
            or item == "--mount"
            and any(
                f"dst={path},readonly" in worker[i + 1] for path in ("/model", "/draft")
            )
        ):
            command.extend((item, worker[i + 1]))
    setup = (
        "set -euo pipefail; source /launch/engine-runtime-env.sh; "
        "uv venv --clear --system-site-packages /tmp/k31-dynamo-engine; "
        "export VLLM_RS_PYTHON=/tmp/k31-dynamo-engine/bin/python; "
        '"$VLLM_RS_PYTHON" /launch/patches/mooncake-handoff/install.py; '
        'exec "$VLLM_RS_PYTHON" -B /launch/ops/check_image_runtime.py "$1" --inside'
    )
    command.extend(
        ("--entrypoint", "/bin/bash", image, "-c", setup, "image-check", args.node)
    )
    if not args.execute:
        print(shlex.join(command))
        return
    image_id = launch.require_image(
        image, launch.PLAN["engine_image"]["source_revision"]
    )
    result = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=720
    )
    report = {
        "status": "passed" if result.returncode == 0 else "failed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "image_ref": image,
        "image_id": image_id,
        "node": args.node,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "scope": "CPU-only; no model load, GPU or network transport verification",
    }
    output = ROOT / "validation" / f"image-runtime-{args.node}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{report['status']}: {output}")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
