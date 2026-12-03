# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse the established window rules with compact binary numeric records."""

import gzip
import json
import math
import struct

import analyze_run as analysis

TURN = struct.Struct("<qBqqqddd")
OCCUPANCY = struct.Struct("<qi")
original_rows = analysis.rows


def rows(path):
    if path.name == "request-metrics.jsonl" and not path.exists():
        with path.with_name("turns.bin").open("rb") as stream:
            index = 0
            while data := stream.read(TURN.size * 10000):
                data = data[: len(data) // TURN.size * TURN.size]
                for (
                    end,
                    status,
                    prompt,
                    completion,
                    cached,
                    ttft,
                    tpot,
                    decode,
                ) in TURN.iter_unpack(data):
                    yield {
                        "kind": "turn",
                        "id": index,
                        "status": ("succeeded", "failed", "cancelled")[status],
                        "response_completed_ns": end,
                        "turn_completed_ns": end,
                        "usage": {
                            k: v if v >= 0 else None
                            for k, v in zip(
                                ("prompt_tokens", "completion_tokens", "cached_tokens"),
                                (prompt, completion, cached),
                            )
                        },
                        "metrics": {
                            k: {
                                "value": v,
                                "availability": "available"
                                if math.isfinite(v)
                                else "unavailable",
                            }
                            for k, v in zip(
                                ("ttft", "tpot", "decode_throughput"),
                                (ttft, tpot, decode),
                            )
                        },
                    }
                    index += 1
    elif path.name == "occupancy-metrics.jsonl" and not path.exists():
        with path.with_name("in-flight.bin").open("rb") as stream:
            while data := stream.read(OCCUPANCY.size * 10000):
                data = data[: len(data) // OCCUPANCY.size * OCCUPANCY.size]
                for at, value in OCCUPANCY.iter_unpack(data):
                    yield {"kind": "in_flight", "at_ns": at, "value": value}
    elif path.name == "server-metrics.jsonl" and not path.exists():
        try:
            with gzip.open(path.with_suffix(".jsonl.gz"), "rt") as stream:
                for line in stream:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        except EOFError:
            return  # Live gzip capture may not have a closing trailer yet.
    else:
        yield from original_rows(path)


analysis.rows = rows
if __name__ == "__main__":
    analysis.main()
