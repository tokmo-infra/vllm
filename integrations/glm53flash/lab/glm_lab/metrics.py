# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional P-side attribution. Only scrape between waves."""

import math
import urllib.request

SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")
REQUEST = {
    "vllm:request_prompt_tokens_sum": "prompt",
    "vllm:request_prompt_tokens_count": "count",
}


def parse(lines, ranks):
    metrics = {str(i): {} for i in range(ranks)}
    for line in lines:
        name = line.partition("{")[0]
        if name not in REQUEST and name != "vllm:prompt_tokens_by_source_total":
            continue
        labels, value = line.split("{", 1)[1].split("}", 1)
        pairs = dict(
            field.split("=", 1) for field in labels.replace('"', "").split(",")
        )
        rank, source = pairs["engine"], REQUEST.get(name) or pairs["source"]
        val = float(value.strip())
        if (
            pairs.get("model_name") != "glm-5.3-flash"
            or rank not in metrics
            or source in metrics[rank]
            or not math.isfinite(val)
            or val < 0
            or not val.is_integer()
        ):
            raise ValueError("invalid P counter")
        metrics[rank][source] = int(val)
    if not metrics or any(
        set(m) != set(SOURCES).union(REQUEST.values()) for m in metrics.values()
    ):
        raise ValueError("incomplete P counters")
    return metrics


def snapshot(url, ranks):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        url, timeout=3
    ) as r:
        return parse((line.decode() for line in r), ranks)


def attribute(before, after, wave):
    ranks = {
        rank: {s: after[rank][s] - values[s] for s in values}
        for rank, values in before.items()
    }
    if any(v < 0 for r in ranks.values() for v in r.values()):
        raise ValueError("P counter reset")
    totals = {
        s: sum(r[s] for r in ranks.values()) for s in (*SOURCES, *REQUEST.values())
    }
    # Mooncake _truncate_mamba_request_for_prefill leaves the final token to D.
    # Reconcile each P rank against its *own* request-count and prompt histogram.
    rows = wave["rows"]
    aligned = (
        all(
            sum(r[k] for k in SOURCES) + r["count"] == r["prompt"]
            for r in ranks.values()
        )
        and totals["count"] == len(rows)
        and totals["prompt"] == sum(r["prompt"] for r in rows)
        and totals["local_cache_hit"] + totals["external_kv_transfer"]
        == sum(r["cached"] for r in rows)
    )
    return dict(
        per_rank=ranks,
        totals=totals,
        aligned=aligned,
        local_compute_per_wall_second=totals["local_compute"] / wave["seconds"],
    )
