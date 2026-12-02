# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Startup-only admission for a single-host, ordered DP/EP group."""

import regex as re

_UUID = re.compile(r"[0-9a-f]{32}")


def cuda_uuid(value):
    text = str(value).lower().removeprefix("gpu-").replace("-", "")
    if not _UUID.fullmatch(text) or int(text, 16) == 0:
        raise ValueError("Expected a physical CUDA UUID")
    return text


def topology_error(records, ranks):
    if not ranks or len(records) != len(ranks) or len(set(ranks)) != len(ranks):
        return "Duplicate or missing DP worker"
    if [row["rank"] for row in records] != list(range(len(ranks))):
        return "DP collective order mismatch"
    if [row["global_rank"] for row in records] != list(ranks):
        return "Global worker order mismatch"
    if any(row["error"] is not None for row in records):
        return str([row["error"] for row in records if row["error"]])
    if len({row["boot_id"] for row in records}) != 1 or not records[0]["boot_id"]:
        return "Native IPC requires workers on the same booted Linux host"
    if len({row["uuid"] for row in records}) != len(ranks):
        return "Native IPC requires distinct physical GPUs"
    if any(row["choice"] != records[0]["choice"] for row in records):
        return "Workers disagree on native configuration or build"
    for src in records:
        for dst in records:
            # Some launchers expose only one device per worker. In that case
            # actual IPC registration/probes below decide (never ordinal math).
            if dst["uuid"] in src["blocked"]:
                return f"CUDA reports no peer access {src['rank']}->{dst['rank']}"
    return None
