# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch the authorized C160/A240 SWE768 experiment after service acceptance."""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch  # noqa: E402

BENCH = ROOT / "performance/c160-a240-swe768-20261203"
parser = argparse.ArgumentParser()
parser.add_argument("--run-number", type=int, default=1)
args = parser.parse_args()
assert args.run_number >= 1
RUN = BENCH / f"result/run-{args.run_number:03d}"
IMAGE = "sha256:bd8a5d7a8774800c92d714c0c226b32c1863f929150f36efd610aebcd12a335d"
CONTAINER = f"kimi31-dynamo-20261203-c160-a240-swe768-r{args.run_number:03d}"
CACHE = str(ROOT / "state/benchmark-cache")
CLIENT = "/data2/perf/perf-benchmark"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


launch.require_node("93")
service = json.loads((ROOT / "validation/service-acceptance.json").read_text())
assert service["passed"] and service["base"] == "http://11.5.0.92:39620"
corpus_check = json.loads((ROOT / "validation/corpus-requests.json").read_text())
assert corpus_check["passed"]
for name, expected in corpus_check["source_sha256"].items():
    assert digest(BENCH / name) == expected, (
        f"Revalidate changed request builder: {name}"
    )
cold_reset = json.loads(
    (ROOT / f"validation/cold-reset-run{args.run_number:03d}.json").read_text()
)
assert (
    cold_reset["passed"]
    and cold_reset["l2_gib"] == 2592
    and cold_reset["l3_gib"] == 49160
)
assert time.time() - cold_reset["checked_at"] < 600, "Cache reset receipt is stale"
launch.verify_workers()
launch.http("http://11.5.0.92:39620/health")
assert not launch.container_id(CONTAINER), "Benchmark container already exists"
assert not RUN.exists(), "Use a fresh output directory; do not overwrite a run"
config = json.loads((BENCH / "benchmark.yaml").read_text())
config["pipeline"]["saver"]["settings"]["path"] = (
    f"result/run-{args.run_number:03d}/results.db"
)
config_path = BENCH / f"benchmark-run-{args.run_number:03d}.json"
config_path.write_text(json.dumps(config, indent=2) + "\n")
scheduler = config["pipeline"]["scheduler"]["settings"]
assert scheduler == {
    "max_active_sessions": 240,
    "max_concurrency": 160,
    "stop_on_underfill": False,
}
assert (
    config["pipeline"]["executor"]["settings"]["base_url"] == "http://11.5.0.92:39620"
)
receipt = json.loads((ROOT / "validation/prepared-corpus.json").read_text())
dataset = Path(receipt["path"])
assert dataset.stat().st_size == receipt["bytes"]
assert digest(dataset) == receipt["sha256"]
prepared = Path(CACHE) / "prepared" / receipt["prepared_key"] / "manifest.json"
assert digest(prepared) == receipt["prepared_manifest_sha256"]
head = subprocess.check_output(
    ["sudo", "-u", "eng-yangyufei", "git", "-C", CLIENT, "rev-parse", "HEAD"], text=True
).strip()
assert head == "3233e5c417957245216d94814c5d92f87aba3619"
assert not subprocess.check_output(
    [
        "sudo",
        "-u",
        "eng-yangyufei",
        "git",
        "-C",
        CLIENT,
        "status",
        "--porcelain",
        "--untracked-files=no",
    ],
    text=True,
).strip()
launch.require_image(IMAGE)
RUN.mkdir(parents=True)
os.chown(RUN, 1005, 2004)
(RUN / "benchmark-config.json").write_text(json.dumps(config, indent=2) + "\n")
(RUN / "prepared-cache.json").write_text(json.dumps(receipt, indent=2) + "\n")
environment = {
    "NO_PROXY": "*",
    "no_proxy": "*",
    "PYTHONPATH": CLIENT,
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "HF_HOME": CACHE + "/hf",
    "PERF_BENCHMARK_PREPARED_CACHE": CACHE + "/prepared",
    "HF_DATASETS_CACHE": CACHE + "/datasets",
    "XDG_CACHE_HOME": CACHE,
}
command = [
    "docker",
    "create",
    "--name",
    CONTAINER,
    "--pull=never",
    "--runtime=runc",
    "--network=host",
    "--memory=64g",
    "--cpuset-cpus=64-95,192-223",
    "--user=1005:1005",
    "--group-add=2004",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--restart=no",
    "--mount=type=bind,src=/data2,dst=/data2",
    "--mount=type=bind,src=/data,dst=/data,readonly",
    "--workdir",
    str(BENCH),
]
for key, value in environment.items():
    command += ["--env", key + "=" + value]
command += [
    "--entrypoint",
    CLIENT + "/.venv/bin/python",
    IMAGE,
    str(BENCH / "benchmark_dynamo.py"),
    "run",
    str(config_path),
]
container_id = subprocess.check_output(command, text=True).strip()
record = {
    "container_id": container_id,
    "container": CONTAINER,
    "image": IMAGE,
    "concurrency": 160,
    "active_sessions": 240,
    "p_ranks": 8,
    "d_ranks": 8,
    "router": "http://11.5.0.92:39620",
    "client": "b300-93",
    "client_commit": head,
    "reference_turns": 67716,
    "formal_start_terminal_turn": 27087,
    "dataset": receipt,
    "service_acceptance": service,
    "corpus_request_validation": corpus_check,
    "dynamo_version": launch.PLAN["control_plane"]["dynamo_version"],
    "engine_image": launch.PLAN["engine_image"]["image_ref"],
    "cold_reset": cold_reset,
    "accepted_store": {"owners": 12, "l2_gib": 2592, "l3_gib": 49160},
    "command": command,
    "created_at": time.time(),
    "session_header": "stable SHA256(cache_salt, session.id, session.ordinal)",
}
with (RUN / "observer.log").open("w") as log:
    observer = subprocess.Popen(
        [sys.executable, str(BENCH / "observe.py"), str(RUN), CONTAINER],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
record["observer_pid"] = observer.pid
subprocess.run(["docker", "start", CONTAINER], check=True)
record.update(state="running", started_at=time.time())
(RUN / "launch-receipt.json").write_text(json.dumps(record, indent=2) + "\n")

for _ in range(30):
    try:
        with sqlite3.connect(f"file:{RUN / 'results.db'}?mode=ro", uri=True) as db:
            row = db.execute("SELECT run_id FROM runs").fetchone()
        if row:
            record["run_id"] = row[0]
            (RUN / "launch-receipt.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            break
    except sqlite3.OperationalError:
        pass
    time.sleep(1)
print(
    json.dumps(
        {
            k: record[k]
            for k in ("container", "concurrency", "active_sessions", "router", "state")
        },
        ensure_ascii=False,
    ),
    flush=True,
)
