# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reused SWE compact collector from the existing dsv41 deployment.

SWE-only capacity entry point: native transport, compact numeric measurements.

No prompt/response text, IDs, profiles, per-event ITL, DuckDB fact tables or
per-request SQLite writes are retained. Offline reports use all numeric samples,
not sampled percentiles. The native scheduler, HTTP clocks and limits are intact.
"""

import json
import math
import os
import struct
import time
from collections import Counter
from pathlib import Path
from types import MappingProxyType

from perf_benchmark.core.models import freeze_snapshot
from perf_benchmark.pipeline.contracts.executor import (
    AttemptInput,
    ExecutorSession,
    ExecutorTurn,
)
from perf_benchmark.pipeline.contracts.metrics import MetricUpdate, TrialMetricReport
from perf_benchmark.pipeline.results.measurement import (
    AttemptFact,
    OccupancyFact,
    SessionFact,
)
from perf_benchmark.plugins import register_plugin
from perf_benchmark.plugins.executor.openai_chat import request as chat_request
from perf_benchmark.plugins.metrics.standard import StandardMetrics, parse_settings
from perf_benchmark.plugins.metrics.standard.catalog import METRIC_CATALOG
from perf_benchmark.plugins.metrics.standard.formulas import request_values, scalar

# end_ns, status, prompt, completion, cached, TTFT seconds, TPOT ms, Decode tok/s.
TURN = struct.Struct("<qBqqqddd")
OCCUPANCY = struct.Struct("<qi")
STATUSES = ("succeeded", "failed", "cancelled")


def install_snapshot_fastpath():
    """Use the sealed open-swe schema; history is already inside each snapshot."""
    original_capture = AttemptInput.capture.__func__
    original_body = chat_request._build_body

    def capture(
        cls, session, turn, live_history, *, attempt, payloads, trace_context=None
    ):
        if (
            turn.context_mode != "snapshot"
            or turn.metadata.get("history_policy") != "recorded_swe_tool_trace"
        ):
            return original_capture(
                cls,
                session,
                turn,
                live_history,
                attempt=attempt,
                payloads=payloads,
                trace_context=trace_context,
            )
        if type(attempt) is not int or attempt <= 0:
            raise ValueError("invalid attempt")
        index = turn.ordinal
        assert session.turns[index] is turn, "SWE turn ordinals must be contiguous"
        assert not live_history, (
            "recorded SWE snapshots cannot require live continuation"
        )
        return cls(
            ExecutorSession(
                session.id, session.ordinal, freeze_snapshot(session.metadata)
            ),
            ExecutorTurn.capture(turn),
            (),
            MappingProxyType({}),
            attempt,
            index == len(session.turns) - 1,
            payloads,
            trace_context,
        )

    def body(parameters, value, check_collision=False):
        if (
            value.turn.context_mode == "snapshot"
            and value.turn.metadata.get("history_policy") == "recorded_swe_tool_trace"
        ):
            # Pinned normalization emits exactly messages and optional tools;
            # never parse the entire growing snapshot to check these two keys.
            collision = {"messages", "tools"} & parameters.keys()
            if collision:
                raise ValueError(
                    "extra_body conflicts with SWE dataset fields: "
                    + ", ".join(sorted(collision))
                )
            return original_body(parameters, value, False)
        return original_body(parameters, value, check_collision)

    AttemptInput.capture = classmethod(capture)
    chat_request._build_body = body


class CompactBackend:
    def __init__(self, settings, *, root=None):
        self.settings = settings
        self.root = Path(root or os.environ["BENCH_RUN_DIR"])
        self.counts, self.errors = Counter(), Counter()
        self.in_flight = 0
        self.active_sessions = 0
        self.last_flush = time.monotonic()

    def open(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.turns = (self.root / "turns.bin").open("xb", buffering=1024 * 1024)
        self.occupancy = (self.root / "in-flight.bin").open("xb", buffering=1024 * 1024)
        self.active_sessions_file = (self.root / "active-sessions.bin").open(
            "xb", buffering=1024 * 1024
        )
        (self.root / "compact-format.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "turn_struct": TURN.format,
                    "turn_bytes": TURN.size,
                    "turn_fields": [
                        "end_ns",
                        "status",
                        "prompt_tokens",
                        "completion_tokens",
                        "cached_tokens",
                        "ttft_s",
                        "tpot_ms",
                        "decode_tok_s",
                    ],
                    "occupancy_struct": OCCUPANCY.format,
                    "occupancy_bytes": OCCUPANCY.size,
                    "active_sessions_file": "active-sessions.bin",
                    "active_sessions_struct": OCCUPANCY.format,
                    "statuses": STATUSES,
                    "missing_integer": -1,
                    "missing_float": "NaN",
                    "percentiles": (
                        "exact nearest rank over same-window successful requests; "
                        "computed offline"
                    ),
                    "maxtpm": (
                        "offline recomputation from first_pass_terminal_turns>=40% "
                        "and native in-flight transitions; 60s sustained underfill, "
                        "rewind to beginning"
                    ),
                    "not_retained": [
                        "request/response text",
                        "per-token ITL",
                        "per-request IDs/profiles",
                        "per-attempt success metrics",
                    ],
                },
                indent=2,
            )
            + "\n"
        )

    def flush(self):
        self.turns.flush()
        self.occupancy.flush()
        self.active_sessions_file.flush()
        temporary = self.root / "compact-status.tmp"
        temporary.write_text(
            json.dumps(
                {
                    "wall_ns": time.time_ns(),
                    "counts": dict(self.counts),
                    "errors": dict(self.errors),
                    "in_flight": self.in_flight,
                    "active_sessions": self.active_sessions,
                }
            )
            + "\n"
        )
        temporary.replace(self.root / "compact-status.json")
        self.last_flush = time.monotonic()

    def consume(self, facts):
        output, turns, occupancy, active = [], bytearray(), bytearray(), bytearray()
        for fact in facts:
            if isinstance(fact, OccupancyFact):
                if fact.kind == "in_flight":
                    occupancy.extend(OCCUPANCY.pack(fact.at_ns, fact.value))
                    self.in_flight = fact.value
                elif fact.kind == "active_sessions":
                    active.extend(OCCUPANCY.pack(fact.at_ns, fact.value))
                    self.active_sessions = fact.value
                continue
            if isinstance(fact, AttemptFact):
                output.append(MetricUpdate("attempt", fact.id, {}, fact.attempts))
                continue
            if isinstance(fact, SessionFact):
                self.counts["sessions_" + fact.status] += 1
                output.append(MetricUpdate("session", fact.id, {}))
                continue
            self.counts["offered"] += 1
            self.counts["admitted"] += fact.request_ns is not None
            self.counts[fact.status] += 1
            if fact.error:
                key = f"HTTP {fact.http_status}: {fact.error[:256]}"
                if key not in self.errors and len(self.errors) >= 64:
                    key = "other_errors"
                self.errors[key] += 1
            values = request_values(fact)
            usage = [
                fact.usage.get(k)
                for k in ("prompt_tokens", "completion_tokens", "cached_tokens")
            ]
            usage = [v if type(v) is int and v >= 0 else -1 for v in usage]
            latencies = [values[k] for k in ("ttft", "tpot", "decode_throughput")]
            latencies = [
                float(v) if v is not None and math.isfinite(v) else math.nan
                for v in latencies
            ]
            latencies[0] /= 1000  # Native request_values TTFT is ms; public unit is s.
            end = fact.response_completed_ns or fact.turn_completed_ns
            assert end is not None
            turns.extend(
                TURN.pack(end, STATUSES.index(fact.status), *usage, *latencies)
            )
            metrics = {
                name: scalar(
                    METRIC_CATALOG[name],
                    values[name],
                    source="native_transport_clocks+server_usage",
                )
                for name in ("ttft", "tpot", "decode_throughput", "e2e")
            }
            output.append(MetricUpdate("turn", fact.id, metrics))
        self.turns.write(turns)
        self.occupancy.write(occupancy)
        self.active_sessions_file.write(active)
        if time.monotonic() - self.last_flush >= 5:
            self.flush()
        return output

    def finalize_trial(self, fact):
        self.flush()
        return TrialMetricReport(
            (),
            (),
            {k: self.counts[k] for k in ("offered", "admitted", *STATUSES)},
            {
                "metrics_backend": "compact-performance-v1",
                "formal_statistics": "offline recomputation; no native maxtpm claim",
                "errors": dict(self.errors),
                "reference_turns": fact.scheduling.dataset_turn_count,
            },
        )

    def release_trial(self, trial_id):
        pass

    def finalize_run(self, run_id):
        return ()

    def close(self):
        self.flush()
        self.turns.close()
        self.occupancy.close()
        self.active_sessions_file.close()


@register_plugin(
    stage="metrics",
    name="compact-performance",
    description="SWE capacity run numeric facts; offline exact window statistics",
    settings_parser=parse_settings,
)
class CompactMetrics(StandardMetrics):
    def create_backend(self, *, seed):
        return CompactBackend(self.settings)


def main():
    import sys

    import yaml

    if len(sys.argv) != 3 or sys.argv[1] != "run":
        raise SystemExit("Usage: compact_benchmark.py run CONFIG.yaml")
    config_path = Path(sys.argv[2]).resolve()
    config = yaml.safe_load(config_path.read_text())
    assert config["pipeline"]["metrics"]["plugin"] == "compact-performance"
    assert config["pipeline"]["saver"]["settings"]["summary_only"] is True
    root = (
        (config_path.parent / config["pipeline"]["saver"]["settings"]["path"])
        .resolve()
        .parent
    )
    if (root / "turns.bin").exists() or (root / "results.db").exists():
        raise SystemExit("Run output already exists; set a fresh saver path in YAML")
    os.environ["BENCH_RUN_DIR"] = str(root)
    install_snapshot_fastpath()
    root.mkdir(parents=True, exist_ok=True)
    offset = time.time_ns() - time.perf_counter_ns()
    from perf_benchmark.runtime.http.rust_executor import RustHttpExecutorRuntime

    original = RustHttpExecutorRuntime.execute_attempt
    first = False

    async def execute(self, prepared, signal):
        nonlocal first
        if not first:
            first = True
            (root / "measurement-start.json").write_text(
                json.dumps(
                    {
                        "first_submit_wall_ns": time.time_ns(),
                        "first_submit_monotonic_ns": time.perf_counter_ns(),
                        "clock_offset_ns": offset,
                        "definition": (
                            "first native execute_attempt submission; "
                            "excludes client preparation"
                        ),
                    }
                )
                + "\n"
            )
        return await original(self, prepared, signal)

    RustHttpExecutorRuntime.execute_attempt = execute
    from perf_benchmark.app.main import console_main

    raise SystemExit(console_main())


if __name__ == "__main__":
    main()
