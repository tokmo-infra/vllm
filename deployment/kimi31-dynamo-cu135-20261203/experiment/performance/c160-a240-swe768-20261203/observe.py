# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gzip
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SERVERS = {"P92": "http://11.5.0.92:39580", "D93": "http://11.5.0.93:39581"}


run = Path(sys.argv[1])
container = sys.argv[2]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
targets = [
    (role, base + "/metrics") for role, base in SERVERS.items() if role != "Router"
]
targets.append(("Router", "http://11.5.0.92:39620/metrics"))


def scrape(item):
    role, url = item
    try:
        with opener.open(url, timeout=4) as response:
            values = response.read().decode()
        return role, {
            "text": "\n".join(
                line
                for line in values.splitlines()
                if line and not line.startswith("#") and "_bucket{" not in line
            )
        }
    except OSError as error:
        return role, {"error": str(error)}


seen_running = False
initial = time.monotonic()
with (
    gzip.open(run / "server-metrics.jsonl.gz", "xt", compresslevel=3) as output,
    ThreadPoolExecutor(5) as pool,
):
    while True:
        tick = time.monotonic()
        result = subprocess.run(
            ["docker", "inspect", "--format", "{{json .State}}", container],
            check=False,
            capture_output=True,
            text=True,
        )
        state = (
            json.loads(result.stdout) if result.returncode == 0 else {"Running": False}
        )
        seen_running = seen_running or state["Running"]
        output.write(
            json.dumps(
                {
                    "wall_ns": time.time_ns(),
                    "benchmark_state": state,
                    "targets": dict(pool.map(scrape, targets)),
                }
            )
            + "\n"
        )
        output.flush()
        if (seen_running and not state["Running"]) or (
            not seen_running and tick - initial > 180
        ):
            break
        time.sleep(max(0, 5 - (time.monotonic() - tick)))
