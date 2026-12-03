# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reset the idle experiment's GPU, Store and frontend caches before a run."""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-number", type=int, default=1)
    args = parser.parse_args()
    path = ROOT / f"validation/cold-reset-run{args.run_number:03d}.json"
    launch.require_node("92")
    assert not path.exists(), "Keep previous receipts; choose a fresh run number"
    launch.verify_store()
    launch.verify_workers()
    record = {"status": "checking", "started_at": time.time(), "actions": []}
    path.write_text(json.dumps(record, indent=2) + "\n")
    for node, cfg in launch.NODES.items():
        port = launch.PLAN["ports"][cfg["role"]]["http"]
        base = f"http://{launch.node_ip(node)}:{port}"
        body = launch.http(base + "/metrics").decode()
        values = re.findall(
            r"^vllm:num_requests_(?:running|waiting)\{[^\n]*\} (\S+)$",
            body,
            re.MULTILINE,
        )
        assert len(values) >= 2 and all(float(v) == 0 for v in values)
        record.setdefault("idle", {})[node] = values
    for node, external in (("92", False), ("93", False), ("92", True)):
        port = launch.PLAN["ports"][launch.NODES[node]["role"]]["http"]
        url = f"http://{launch.node_ip(node)}:{port}/reset_prefix_cache"
        url += f"?reset_running_requests=false&reset_external={str(external).lower()}"
        request = urllib.request.Request(url, data=b"", method="POST")
        with launch.HTTP.open(request, timeout=150) as response:
            result = json.load(response)
        assert result.get("success") is True, result
        record["actions"].append({"node": node, "external": external, "result": result})
        path.write_text(json.dumps(record, indent=2) + "\n")
    deadline = time.monotonic() + 240
    while True:
        body = launch.http(launch.STORE["metrics"]).decode()
        counters = {
            name: float(value)
            for name, value in re.findall(
                r"^(master_key_count|master_allocated_bytes|"
                r"master_allocated_file_size_bytes) (\S+)$",
                body,
                re.MULTILINE,
            )
        }
        if len(counters) == 3 and all(v == 0 for v in counters.values()):
            break
        assert time.monotonic() < deadline, counters
        time.sleep(2)
    frontend = launch.PREFIX + "frontend"
    subprocess.run(["docker", "restart", "--timeout", "30", frontend], check=True)
    deadline = time.monotonic() + 180
    while True:
        try:
            launch.http("http://11.5.0.92:39620/health")
            break
        except OSError:
            assert time.monotonic() < deadline
            time.sleep(2)
    launch.verify_discovery()
    record.update(
        status="cleared",
        passed=True,
        checked_at=time.time(),
        l2_gib=2592,
        l3_gib=49160,
        store_counters=counters,
        frontend_restarted=frontend,
    )
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
