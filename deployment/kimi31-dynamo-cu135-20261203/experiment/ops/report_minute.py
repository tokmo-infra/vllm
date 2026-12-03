# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Produce one non-overlapping performance report for the running 1P1D benchmark.

Pipeline: read reporting-state.json -> snapshot the newest complete minute(s)
that do not overlap the previously reported window -> render the two-table
report -> advance reporting-state.json -> print the report.

Read-only toward the model service and the benchmark: it copies evidence files
and writes only under result/run-<n>/reports/ plus reporting-state.json.

Usage:
  python3 ops/report_minute.py                # 1 complete minute, latest
  python3 ops/report_minute.py --minutes 5
  python3 ops/report_minute.py --run-number 2 --no-state
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTOMATION = ROOT / "performance-report-automation.json"
OPS = ROOT / "ops"


def state(path):
    if path.is_file():
        return json.loads(path.read_text())
    return {"last_reported_end_ns": 0, "last_reported_end_wall_ns": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("performance/c160-a240-swe768-20261203"),
    )
    parser.add_argument("--expected-run-id")
    parser.add_argument("--run-number", type=int, default=1)
    parser.add_argument("--minutes", type=int, default=1)
    parser.add_argument("--no-state", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    bench = (ROOT / args.benchmark_dir).resolve()
    assert bench.is_relative_to(ROOT / "performance"), (
        "Benchmark must be inside this experiment"
    )
    state_path = bench / "reporting-state.json"
    launch = json.loads(
        (bench / f"result/run-{args.run_number:03d}/launch-receipt.json").read_text()
    )
    assert not args.expected_run_id or launch["run_id"] == args.expected_run_id, (
        "Run identity mismatch"
    )
    previous = state(state_path)
    if previous.get("run_id") != launch["run_id"]:
        previous = {}
    command = [
        sys.executable,
        str(OPS / "snapshot_benchmark.py"),
        "--benchmark-dir",
        str(bench),
        "--expected-run-id",
        launch["run_id"],
        "--run-number",
        str(args.run_number),
        "--after-ns",
        str(previous.get("last_reported_end_ns") or 0),
    ]
    if not args.formal:
        command += ["--sample-minutes", str(args.minutes)]
    captured = subprocess.run(command, check=False, capture_output=True, text=True)
    if captured.returncode != 0:
        print("SNAPSHOT_FAILED " + captured.stderr.strip().splitlines()[-1])
        return 1
    summary = json.loads(captured.stdout.strip().splitlines()[-1])
    capture = Path(summary["evidence_directory"])
    if not summary.get("window"):
        automation = json.loads(AUTOMATION.read_text()) if AUTOMATION.is_file() else {}
        print(
            json.dumps(
                {
                    "status": summary.get("status"),
                    "reason": summary.get("formal_boundary", {}).get("reason")
                    or summary.get("reason"),
                    "progress_percent": summary.get("progress_percent"),
                    "terminal_turns": summary.get("terminal_turns"),
                    "cadence_minutes": automation.get("cadence_minutes"),
                    "note": "no new complete minute after the previous report",
                    "previous_end_wall_ns": previous.get("last_reported_end_wall_ns"),
                },
                ensure_ascii=False,
            )
        )
        return 0

    render_command = [sys.executable, str(OPS / "render_performance.py"), str(capture)]
    if args.skip_baseline:
        render_command.append("--skip-baseline")
    rendered = subprocess.run(
        render_command, check=False, capture_output=True, text=True
    )
    if rendered.returncode != 0:
        print("RENDER_FAILED " + rendered.stderr.strip().splitlines()[-1])
        return 1
    report_path = capture / "performance.md"
    if not args.no_state:
        automation = json.loads(AUTOMATION.read_text()) if AUTOMATION.is_file() else {}
        state_path.write_text(
            json.dumps(
                {
                    "run_id": json.loads((capture / "launch-receipt.json").read_text())[
                        "run_id"
                    ],
                    "last_reported_end_ns": summary["window"]["end_ns"],
                    "last_reported_end_wall_ns": summary["window"]["end_wall_ns"],
                    "last_report_path": str(report_path.relative_to(ROOT)),
                    "updated_at": __import__("time").time(),
                    "automation_id": automation.get("id"),
                    "cadence_minutes": automation.get("cadence_minutes"),
                },
                indent=2,
            )
            + "\n"
        )
    if args.json:
        print(
            json.dumps(
                {
                    "window": summary["window"],
                    "report_path": str(report_path),
                    "summary": summary,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(report_path.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
