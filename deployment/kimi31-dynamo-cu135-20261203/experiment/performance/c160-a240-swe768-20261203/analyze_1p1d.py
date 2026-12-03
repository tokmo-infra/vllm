# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply the SWE768 window definitions and report both active model APIs."""

import io
import json
import re
import sys
from bisect import bisect_right
from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_compact_run  # noqa: E402

analysis = analyze_compact_run.analysis


ROLES = ("P92", "D93")


def monitoring(path, start, end):
    observations = {
        role: analysis.monitoring_one(path, start, end, role) for role in ROLES
    }
    return {
        key: {
            role: record.get(key, {}).get(role) for role, record in observations.items()
        }
        for key in ("waiting_requests", "preemptions")
    }


def values(row, role, pattern):
    text = row["targets"].get(role, {}).get("text", "")
    return pattern.findall(text)


def cache_counters(snapshots, a, b):
    times = [s["wall_ns"] for s in snapshots]
    parsed = [
        {
            key: analysis.prometheus(value.get("text", ""))
            for key, value in s["targets"].items()
        }
        for s in snapshots
    ]

    def series(index, name, source):
        return {
            (key, labels): value
            for key in ["P92"]
            for (metric, labels), value in parsed[index].get(key, {}).items()
            if metric == name
            and (source is None or dict(labels).get("source") == source)
        }

    def at(stamp, name, source):
        i = bisect_right(times, stamp) - 1
        if i < 0 or i + 1 >= len(times) or times[i + 1] - times[i] > 7_000_000_000:
            return None
        left, right = series(i, name, source), series(i + 1, name, source)
        if (
            len(left) != 1
            or set(left) != set(right)
            or any(right[k] < left[k] for k in left)
        ):
            return None
        fraction = (stamp - times[i]) / (times[i + 1] - times[i])
        return {k: left[k] + (right[k] - left[k]) * fraction for k in left}

    def delta(name, source=None):
        left, right = at(a, name, source), at(b, name, source)
        if left is None or right is None:
            return None
        prior = left
        for i, stamp in enumerate(times):
            if not a < stamp < b:
                continue
            current = series(i, name, source)
            if set(current) != set(prior) or any(
                current[k] < prior[k] for k in current
            ):
                return None
            prior = current
        if set(prior) != set(right) or any(right[k] < prior[k] for k in right):
            return None
        return sum(right.values()) - sum(left.values())

    values = {
        "prompt": delta("vllm:prompt_tokens_total"),
        "cached": delta("vllm:prompt_tokens_cached_total"),
        "gpu": delta("vllm:prompt_tokens_by_source_total", "local_cache_hit"),
        "store": delta("vllm:prompt_tokens_by_source_total", "external_kv_transfer"),
        "computed": delta("vllm:prompt_tokens_by_source_total", "local_compute"),
    }
    valid = all(value is not None for value in values.values()) and values["prompt"] > 0
    if valid:
        tolerance = max(2, values["prompt"] * 1e-9)
        valid = (
            0 <= values["cached"] <= values["prompt"]
            and abs(values["cached"] - values["gpu"] - values["store"]) <= tolerance
            and abs(values["prompt"] - values["cached"] - values["computed"])
            <= tolerance
        )
    return {
        "available": valid,
        "deltas": values,
        "ratio": values["cached"] / values["prompt"] if valid else None,
        "gpu_ratio": values["gpu"] / values["prompt"] if valid else None,
        "store_ratio": values["store"] / values["prompt"] if valid else None,
        "scope": (
            "Same wall-clock window, P92 processed-prompt counters; "
            "GPU plus external MooncakeStore, L2/L3 combined. "
            "Different request cohort from client completions; "
            "all D transfer counters excluded."
        ),
        "boundary_method": (
            "Five-second snapshots with linear interpolation at exact "
            "report boundaries; one unique P engine series required, "
            "counter resets and gaps invalidate result."
        ),
        "invariants_checked": [
            "cached = local_cache_hit + external_kv_transfer",
            "prompt = cached + local_compute",
        ],
    }


def tokenizer(snapshots):
    names = [
        "dynamo_frontend_tokenizer_cache_cached_tokens_total",
        "dynamo_frontend_tokenizer_cache_uncached_tokens_total",
    ]
    points = []
    for snapshot in snapshots:
        counters = analysis.prometheus(
            snapshot["targets"].get("Router", {}).get("text", "")
        )
        value = {}
        for name in names:
            series = [
                v
                for (n, labels), v in counters.items()
                if n == name and dict(labels).get("model") == "kimi-k3.1-pro"
            ]
            if len(series) != 1:
                return {"available": False}
            value[name] = series[0]
        if points and any(value[k] < points[-1][k] for k in names):
            return {"available": False}
        points.append(value)
    if not points:
        return {"available": False}
    cached, uncached = [points[-1][k] - points[0][k] for k in names]
    return {
        "available": cached + uncached > 0,
        "cached_tokens": cached,
        "uncached_tokens": uncached,
        "ratio": cached / (cached + uncached) if cached + uncached else None,
        "start_wall_ns": snapshots[0]["wall_ns"],
        "end_wall_ns": snapshots[-1]["wall_ns"],
        "scope": (
            "Run baseline through last snapshot; one Dynamo frontend, "
            "observed tokenizer-cache token path only; not a KV metric "
            "or guaranteed coverage of all tokenization paths."
        ),
    }


def hbm(rows, window):
    pattern = re.compile(r"^vllm:kv_cache_usage_perc\{[^\n]*\} (\S+)$", re.MULTILINE)
    output = {}
    for role in ROLES:
        series = [
            (row["wall_ns"], float(samples[0]))
            for row in rows
            if (samples := values(row, role, pattern)) and len(samples) == 1
        ]
        selected = [
            (stamp, value)
            for stamp, value in series
            if window["start_wall_ns"] <= stamp < window["end_wall_ns"]
        ]
        weight = sum(after[0] - before[0] for before, after in pairwise(selected))
        mean = (
            sum(
                (after[0] - before[0]) * (after[1] + before[1]) / 2
                for before, after in pairwise(selected)
            )
            / weight
            if weight
            else None
        )
        output[role] = {
            "current": series[-1][1] if series else None,
            "current_wall_ns": series[-1][0] if series else None,
            "mean": mean,
            "peak": max((v for _, v in selected), default=None),
            "samples": len(selected),
            "covered_seconds": weight / 1e9,
        }
    return output


def main():
    analysis.monitoring = monitoring
    capture = Path(sys.argv[1])
    with redirect_stdout(io.StringIO()) as captured:
        analysis.main()
    report = json.loads(captured.getvalue())
    report["gpu_ranks"] = {"prefill": 8, "decode": 8}
    report["tps_per_rank"] = (
        report["total_tpm"] / 60 / 16 if report.get("total_tpm") is not None else None
    )
    rows = list(analysis.rows(capture / "server-metrics.jsonl"))
    report["tokenizer_full_run"] = tokenizer(rows)
    if report.get("window"):
        report["hbm"] = hbm(rows, report["window"])
        report["prefill_cache_reuse"] = cache_counters(
            rows,
            report["window"]["start_wall_ns"],
            report["window"]["end_wall_ns"],
        )
        report["prefill_usage_cache_ratio"] = report.get("cached_usage_ratio")
    status = capture / "compact-status.json"
    if status.is_file():
        report["full_error_counts"] = json.loads(status.read_text())["errors"]
    (capture / "analysis-1p1d.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
