#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only deployed-service checks; does not send inference requests."""

import json

import launch


def main():
    launch.verify_store()
    launch.verify_workers()
    launch.verify_discovery()
    node = launch.ROUTER_NODE
    base = f"http://192.168.17.{node}:{launch.PLAN['ports']['frontend']}"
    launch.http(base + "/health")
    models = json.loads(launch.http(base + "/v1/models"))
    launch.require(
        "kimi-k3.1-pro" in [m["id"] for m in models["data"]], "Wrong model registration"
    )
    print(
        json.dumps(
            {
                "service_readiness": "passed",
                "worker_count": len(launch.ACTIVE_NODES),
                "planned_gpu_count": 8 * len(launch.ACTIVE_NODES),
                "runtime_inference_validation": "not_run",
                "models": models,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
