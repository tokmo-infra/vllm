# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read a K3.1 prefill KV transfer JSON object from stdin and write one variant."""

import argparse
import json
import sys

# Ordinary outstanding limit, completed-result TTL, FCFS window, transfer polling.
PROFILES = {
    "control": (64, 2.0, 0, False),
    "uncapped": (0, 2.0, 0, False),
    "ttl": (64, 5.0, 0, False),
    "uncapped-ttl": (0, 5.0, 0, False),
    "priority": (0, 5.0, 32, False),
    "poll": (0, 5.0, 0, True),
    "combined": (0, 5.0, 32, True),
}


def apply_profile(config: dict, profile: str) -> None:
    if config["kv_connector"] != "MultiConnector":
        raise ValueError
    outer = config["kv_connector_extra_config"]
    children = outer["connectors"]
    if len(children) != 2:
        raise ValueError
    by_type = {child["kv_connector"]: child for child in children}
    store = by_type["MooncakeStoreConnector"]
    options = store["kv_connector_extra_config"]
    if (
        by_type["MooncakeConnector"]["kv_role"] != "kv_producer"
        or store["kv_role"] != "kv_both"
        or options.get("lookup_async") is not True
        or options.get("load_async", True) is not True
        or options.get("mamba_checkpoint_retention", "all") != "all"
    ):
        raise ValueError
    limit, ttl, window, poll = PROFILES[profile]
    options.update(
        lookup_max_outstanding=limit,
        lookup_prefetch_ttl_s=ttl,
        lookup_stats_interval_s=30.0,
    )
    outer.update(
        lookup_ready_window=window,
        lookup_ready_margin_s=1.25,
        kv_ready_stats_interval_s=30.0,
        enable_transfer_polling=poll,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    args = parser.parse_args()
    try:
        config = json.load(sys.stdin)
        apply_profile(config, args.profile)
        rendered = json.dumps(config, allow_nan=False, separators=(",", ":"))
    except (KeyError, TypeError, AttributeError, ValueError):
        parser.error(
            "Expected K3.1 prefill MultiConnector JSON with a Mooncake producer "
            "and an asynchronous Mooncake Store (kv_both, retention all)."
        )
    print(rendered)
