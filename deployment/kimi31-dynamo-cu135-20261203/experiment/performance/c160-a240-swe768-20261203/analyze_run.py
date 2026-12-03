# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recompute one immutable benchmark capture using native occupancy events.

Run on a copied run directory. Never reads or modifies serving state.
"""

import argparse
import contextlib
import json
import math
import re
import statistics
from bisect import bisect_right
from collections import Counter
from itertools import groupby
from pathlib import Path

MINUTE = 60_000_000_000


def rows(path):
    with path.open() as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # A bounded live capture may have an incomplete last line.


def boundaries(turns, occupancy, threshold, target, horizon):
    terminal = sorted(
        r.get("response_completed_ns") or r.get("turn_completed_ns")
        for r in turns
        if r.get("response_completed_ns") or r.get("turn_completed_ns")
    )
    if len(terminal) < threshold:
        return {"reason": "first_pass_below_40_percent"}
    crossed = terminal[threshold - 1]
    points = [
        (stamp, list(group)[-1][1])
        for stamp, group in groupby(occupancy, lambda x: x[0])
    ]
    before = [value for stamp, value in points if stamp <= crossed]
    start = (
        crossed
        if before and before[-1] >= target
        else next(
            (
                stamp
                for stamp, value in points
                if crossed < stamp <= horizon and value >= target
            ),
            None,
        )
    )
    result = {
        "threshold_turn": threshold,
        "forty_percent_ns": crossed,
        "start_ns": start,
    }
    if start is None:
        return dict(result, reason="target_concurrency_not_reached_after_40_percent")
    under = None
    end, confirmed = horizon, None
    for stamp, value in points:
        if stamp < start:
            continue
        if under is not None and min(stamp, horizon) - under >= MINUTE:
            end, confirmed = under, under + MINUTE
            break
        if stamp > horizon:
            break
        if value >= target:
            under = None
        elif under is None:
            under = stamp
    if confirmed is None and under is not None and horizon - under >= MINUTE:
        end, confirmed = under, under + MINUTE
    # Until an outstanding underfill is resolved, exclude it from live previews.
    preview_end = min(end, under) if confirmed is None and under is not None else end
    complete_end = start + max(0, (preview_end - start) // MINUTE) * MINUTE
    return dict(
        result,
        end_boundary_ns=end,
        confirmation_ns=confirmed,
        complete_end_ns=complete_end,
        reason="concurrency_under_target_60s" if confirmed else "capture_horizon",
        minutes=(complete_end - start) // MINUTE,
    )


def sample_window(occupancy, target, horizon, after, minutes=10):
    segments, start, under = [], None, None
    for stamp, group in groupby(occupancy, lambda x: x[0]):
        value = list(group)[-1][1]
        if stamp > horizon:
            break
        if start is not None and under is not None and stamp - under >= MINUTE:
            segments.append((start, under))
            start = None
            under = None
        if value >= target:
            if start is None:
                start = stamp
            under = None
        elif start is not None and under is None:
            under = stamp
    if start is not None:
        segments.append((start, under if under is not None else horizon))
    for start, end in reversed(segments):
        end = start + (end - start) // MINUTE * MINUTE
        begin = max(
            start,
            end - minutes * MINUTE,
            start + max(0, math.ceil((after - start) / MINUTE)) * MINUTE,
        )
        if end - begin >= MINUTE:
            return begin, end
    return None


def distribution(values):
    if not values:
        return {"samples": 0}
    values = sorted(values)
    return dict(
        samples=len(values),
        mean=statistics.fmean(values),
        min=values[0],
        max=values[-1],
        **{
            "p" + str(p): values[math.ceil(len(values) * p / 100) - 1]
            for p in (50, 90, 95, 99)
        },
    )


def occupancy_summary(points, a, b, target):
    value = None
    previous = a
    weighted = under = max_under = spell = 0
    observed = []
    for stamp, group in groupby(points, lambda x: x[0]):
        final = list(group)[-1][1]
        if stamp <= a:
            value = final
            continue
        end = min(stamp, b)
        if value is None:
            return {"reason": "missing_initial_occupancy"}
        dt = end - previous
        if dt > 0:
            weighted += value * dt
            observed.append(value)
            if value < target:
                under += dt
                spell += dt
                max_under = max(max_under, spell)
            else:
                spell = 0
        previous = end
        if stamp >= b:
            break
        value = final
    if previous < b:
        dt = b - previous
        weighted += value * dt
        observed.append(value)
        if value < target:
            under += dt
            spell += dt
            max_under = max(max_under, spell)
    return {
        "min": min(observed),
        "max": max(observed),
        "time_weighted_mean": weighted / (b - a),
        "time_at_target_percent": (1 - under / (b - a)) * 100,
        "under_duration_s": under / 1e9,
        "max_under_spell_s": max_under / 1e9,
        "definition": (
            "Native transition events; stop at first60s sustained underfill; "
            "transient turnover dips retained."
        ),
    }


def prometheus(body):
    result = {}
    for line in body.splitlines():
        match = re.match(r"([^ {]+)(?:\{(.*)\})?\s+([^ ]+)", line)
        if not match:
            continue
        name, labels, value = match.groups()
        with contextlib.suppress(ValueError):
            result[
                name, tuple(sorted(re.findall(r'(\w+)="([^"]*)"', labels or "")))
            ] = float(value)
    return result


def monitoring_one(path, a, b, role):
    snapshots = [
        (r["wall_ns"], prometheus(r.get("targets", {}).get(role, {}).get("text", "")))
        for r in rows(path)
    ]
    times = [r[0] for r in snapshots]
    if not snapshots:
        return {}

    def series(index, name):
        return {
            labels: value
            for (metric, labels), value in snapshots[index][1].items()
            if metric == name
        }

    def at(stamp, name):
        i = bisect_right(times, stamp) - 1
        if i < 0 or i + 1 >= len(times) or times[i + 1] - times[i] > 25_000_000_000:
            return None
        left, right = series(i, name), series(i + 1, name)
        if not left or set(left) != set(right):
            return None
        fraction = (stamp - times[i]) / (times[i + 1] - times[i])
        return {k: left[k] + (right[k] - left[k]) * fraction for k in left}

    metric = "vllm:num_preemptions_total"
    left, right = at(a, metric), at(b, metric)
    delta = None
    if left is not None and right is not None and set(left) == set(right):
        prior = left
        continuous = True
        for i, stamp in enumerate(times):
            if a < stamp < b:
                current = series(i, metric)
                if set(current) != set(prior) or any(
                    current[k] < prior[k] for k in current
                ):
                    continuous = False
                    break
                prior = current
        if continuous and all(right[k] >= prior[k] for k in right):
            delta = sum(right.values()) - sum(left.values())
    knots = [a] + [t for t in times if a < t < b] + [b]
    waiting = [at(t, "vllm:num_requests_waiting") for t in knots]
    average = (
        None
        if any(v is None for v in waiting)
        else sum(
            (sum(waiting[i].values()) + sum(waiting[i + 1].values()))
            / 2
            * (knots[i + 1] - knots[i])
            for i in range(len(knots) - 1)
        )
        / (b - a)
    )
    return {
        "preemptions": {role: delta},
        "waiting_requests": {role: average},
        "method": (
            "5s snapshots, linear boundary interpolation, one P or D DP instance; "
            "missing data/counter resets invalidate values"
        ),
    }


def monitoring(path, a, b):
    results = [monitoring_one(path, a, b, role) for role in ("P", "D93")]
    return {
        key: {
            role: item.get(key, {}).get(role)
            for role, item in zip(("P", "D93"), results)
        }
        for key in ("preemptions", "waiting_requests")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--sample-minutes", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--after-ns", type=int, default=0)
    parser.add_argument(
        "--status",
        choices=["running", "completed", "failed", "cancelled"],
        default="running",
    )
    parser.add_argument("--selected-start-ns", type=int)
    parser.add_argument("--selected-end-ns", type=int)
    args = parser.parse_args()
    root = args.capture
    config = json.loads((root / "benchmark-config.json").read_text())
    receipt = json.loads((root / "prepared-cache.json").read_text())
    offset = json.loads((root / "measurement-start.json").read_text())[
        "clock_offset_ns"
    ]
    target = config["pipeline"]["scheduler"]["settings"]["max_concurrency"]
    assert config["pipeline"]["metrics"]["settings"]["maxtpm_start_percent"] == 40
    threshold = math.ceil(receipt["turns"] * 0.4)
    turns = list(
        {
            r["id"]: r
            for r in rows(root / "request-metrics.jsonl")
            if r.get("kind") == "turn"
        }.values()
    )
    occupancy = [
        (r["at_ns"], r["value"])
        for r in rows(root / "occupancy-metrics.jsonl")
        if r["kind"] == "in_flight"
    ]
    # Preserve native ordering for equal-time transitions.
    occupancy.sort(key=lambda r: r[0])
    result = {
        "status": args.status,
        "target_concurrency": target,
        "reference_turns": receipt["turns"],
        "threshold_turn": threshold,
        "terminal_turns": len(turns),
        "progress_percent": len(turns) / receipt["turns"] * 100,
        "full_status_counts": dict(Counter(r["status"] for r in turns)),
        "full_error_counts": dict(
            Counter(str(r.get("error")) for r in turns if r["status"] == "failed")
        ),
    }
    if not turns or not occupancy:
        result["reason"] = "no_requests_or_occupancy"
        print(json.dumps(result))
        return
    horizon = min(
        max(
            r.get("response_completed_ns") or r.get("turn_completed_ns") or 0
            for r in turns
        ),
        occupancy[-1][0],
    )
    proof = boundaries(turns, occupancy, threshold, target, horizon)
    result["formal_boundary"] = proof
    if args.selected_start_ns is not None or args.selected_end_ns is not None:
        assert args.selected_start_ns is not None and args.selected_end_ns is not None
        assert (
            args.selected_end_ns <= horizon
            and args.selected_end_ns > args.selected_start_ns
        )
        assert (args.selected_end_ns - args.selected_start_ns) % MINUTE == 0
        window = (args.selected_start_ns, args.selected_end_ns)
        result["report_type"] = "user_selected_sample"
    elif args.sample:
        window = sample_window(
            occupancy, target, horizon, args.after_ns, args.sample_minutes
        )
        result["report_type"] = "temporary_sample"
    else:
        window = (
            (proof["start_ns"], proof["complete_end_ns"])
            if proof.get("minutes", 0) > 0
            else None
        )
        result["report_type"] = (
            "formal_final" if args.status != "running" else "formal_preview"
        )
    if window is None:
        result["reason"] = "no_complete_qualified_minute"
        print(json.dumps(result))
        return
    a, b = window
    duration = (b - a) / 1e9
    cohort = [
        r
        for r in turns
        if r["status"] == "succeeded"
        and r.get("response_completed_ns") is not None
        and a <= r["response_completed_ns"] < b
    ]

    def valid(value):
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0
        )

    missing = {
        k: sum(not valid(r.get("usage", {}).get(k)) for r in cohort)
        for k in ["prompt_tokens", "completion_tokens", "cached_tokens"]
    }
    totals = {
        k: sum(r["usage"][k] for r in cohort) if not missing[k] else None
        for k in missing
    }
    input_tokens, output_tokens, cached_tokens = (
        totals[k] for k in ["prompt_tokens", "completion_tokens", "cached_tokens"]
    )
    cache_valid = (
        bool(cohort)
        and cached_tokens is not None
        and input_tokens is not None
        and all(
            0 <= r["usage"]["cached_tokens"] <= r["usage"]["prompt_tokens"]
            for r in cohort
        )
    )
    if not cache_valid:
        cached_tokens = None
    price = config["pipeline"]["metrics"]["settings"]["pricing"]
    revenue = (
        (
            (input_tokens - cached_tokens) * price["input_price"]
            + cached_tokens * price["cached_input_price"]
            + output_tokens * price["output_price"]
        )
        / price["per_tokens"]
        * 60
        / duration
        if all(x is not None for x in [input_tokens, output_tokens, cached_tokens])
        else None
    )
    input_tpm = input_tokens * 60 / duration if input_tokens is not None else None
    output_tpm = output_tokens * 60 / duration if output_tokens is not None else None
    total = (
        input_tpm + output_tpm
        if input_tpm is not None and output_tpm is not None
        else None
    )
    result.update(
        window={
            "start_ns": a,
            "end_ns": b,
            "start_wall_ns": a + offset,
            "end_wall_ns": b + offset,
            "minutes": duration / 60,
        },
        successes=len(cohort),
        window_failures=sum(
            r["status"] == "failed"
            and a
            <= (r.get("response_completed_ns") or r.get("turn_completed_ns") or 0)
            < b
            for r in turns
        ),
        usage_missing=missing,
        usage_totals=totals,
        input_tpm=input_tpm,
        output_tpm=output_tpm,
        total_tpm=total,
        tps_per_rank=total / 60 / 16 if total is not None else None,
        average_input=input_tokens / len(cohort)
        if input_tokens is not None and cohort
        else None,
        average_output=output_tokens / len(cohort)
        if output_tokens is not None and cohort
        else None,
        cached_usage_ratio=cached_tokens / input_tokens
        if cache_valid and input_tokens
        else None,
        revenue_discounted=revenue,
        latencies={
            name: distribution(
                [
                    r["metrics"][name]["value"]
                    for r in cohort
                    if r.get("metrics", {}).get(name, {}).get("availability")
                    == "available"
                    and isinstance(r["metrics"][name].get("value"), (int, float))
                    and math.isfinite(r["metrics"][name]["value"])
                ]
            )
            for name in ["ttft", "tpot", "decode_throughput"]
        },
        actual_concurrency=occupancy_summary(occupancy, a, b, target),
        monitoring=monitoring(root / "server-metrics.jsonl", a + offset, b + offset),
    )
    (root / "analysis.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
