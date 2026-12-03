# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy one benchmark observation and analyze the immutable numeric evidence."""

import argparse
import contextlib
import gzip
import json
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument(
    "--benchmark-dir", type=Path, default=Path("performance/c160-a240-swe768-20261203")
)
parser.add_argument("--expected-run-id")
parser.add_argument("--run-number", type=int, default=1)
parser.add_argument("--sample-minutes", type=int, choices=range(1, 11))
parser.add_argument("--after-ns", type=int, default=0)
args = parser.parse_args()
BENCH = (ROOT / args.benchmark_dir).resolve()
assert BENCH.is_relative_to(ROOT / "performance"), (
    "Benchmark must be inside this experiment"
)
run = BENCH / f"result/run-{args.run_number:03d}"
assert not (run / "invalidated.json").exists(), (
    "Do not analyze the invalidated warm-cache run"
)
launch = json.loads((run / "launch-receipt.json").read_text())
assert not args.expected_run_id or launch["run_id"] == args.expected_run_id, (
    "Run identity mismatch"
)
user_stop = run / "user-stop.json"
inspection = subprocess.run(
    ["docker", "inspect", "--format", "{{json .State}}", launch["container"]],
    capture_output=True,
    text=True,
)
if inspection.returncode == 0:
    state = json.loads(inspection.stdout)
elif user_stop.is_file():
    stopped = json.loads(user_stop.read_text())
    assert stopped["run_id"] == launch["run_id"]
    assert stopped["container_id"] == launch["container_id"]
    state = stopped["state_after"]
    assert not state["Running"], "Stop receipt must record a stopped container"
else:
    raise RuntimeError(inspection.stderr.strip())
stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%dT%H%M%S%z")
kind = "sample" if args.sample_minutes else "formal"
destination = run / "reports" / f"{stamp}-{kind}"
destination.mkdir(parents=True)
for name in (
    "benchmark-config.json",
    "prepared-cache.json",
    "measurement-start.json",
    "compact-format.json",
    "compact-status.json",
    "launch-receipt.json",
    "turns.bin",
    "in-flight.bin",
    "active-sessions.bin",
):
    shutil.copyfile(run / name, destination / name)


# Let the next read-only scrape bracket the copied requests' final timestamp.
# Otherwise a snapshot just after a minute boundary can lose waiting/preemption
# metrics even though the observer is healthy and only a few seconds behind.
def last_record_time(name, record):
    data = (destination / name).read_bytes()
    data = data[: len(data) // record.size * record.size]
    return max((row[0] for row in record.iter_unpack(data)), default=0)


offset = json.loads((destination / "measurement-start.json").read_text())[
    "clock_offset_ns"
]
horizon = (
    min(
        last_record_time("turns.bin", struct.Struct("<qBqqqddd")),
        last_record_time("in-flight.bin", struct.Struct("<qi")),
    )
    + offset
)
deadline = time.monotonic() + 8
while True:
    latest = 0
    try:
        with gzip.open(run / "server-metrics.jsonl.gz", "rt") as stream:
            for line in stream:
                with contextlib.suppress(json.JSONDecodeError):
                    latest = json.loads(line)["wall_ns"]
    except EOFError:
        pass
    if latest >= horizon or time.monotonic() >= deadline or not state["Running"]:
        break
    time.sleep(1)
shutil.copyfile(
    run / "server-metrics.jsonl.gz", destination / "server-metrics.jsonl.gz"
)
counts = json.loads((destination / "compact-status.json").read_text())["counts"]
if user_stop.is_file():
    shutil.copyfile(user_stop, destination / user_stop.name)
status = (
    "running"
    if state["Running"]
    else "cancelled"
    if user_stop.is_file()
    else (
        "failed"
        if state["ExitCode"] or counts.get("failed")
        else "cancelled"
        if counts.get("cancelled")
        else "completed"
    )
)
command = [
    sys.executable,
    str(BENCH / "analyze_1p1d.py"),
    str(destination),
    "--status",
    status,
]
if args.sample_minutes:
    command += [
        "--sample",
        "--sample-minutes",
        str(args.sample_minutes),
        "--after-ns",
        str(args.after_ns),
    ]
report = json.loads(subprocess.check_output(command, text=True))
(destination / "container-state.json").write_text(json.dumps(state, indent=2) + "\n")
report["evidence_directory"] = str(destination)
(destination / "analysis-1p1d.json").write_text(json.dumps(report, indent=2) + "\n")
summary = {
    key: report.get(key)
    for key in (
        "status",
        "report_type",
        "terminal_turns",
        "progress_percent",
        "formal_boundary",
        "window",
        "full_status_counts",
        "full_error_counts",
        "successes",
        "window_failures",
        "input_tpm",
        "output_tpm",
        "total_tpm",
        "average_input",
        "average_output",
        "cached_usage_ratio",
        "actual_concurrency",
        "hbm",
        "monitoring",
    )
}
summary["latencies"] = {
    name: {key: values.get(key) for key in ("mean", "p50", "p90", "p99")}
    for name, values in report.get("latencies", {}).items()
    if name != "decode_throughput"
}
summary["evidence_directory"] = str(destination)
print(json.dumps(summary, ensure_ascii=False))
