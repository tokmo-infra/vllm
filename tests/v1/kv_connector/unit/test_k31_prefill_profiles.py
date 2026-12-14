# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import subprocess
import sys
from pathlib import Path

import pytest

from vllm.config import KVTransferConfig

pytestmark = pytest.mark.cpu_test
TOOL = (
    Path(__file__).resolve().parents[4] / "tools/ep_kernels/k31_ep16/prefill_config.py"
)


def _config() -> dict:
    return {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "connectors": [
                {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"},
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "lookup_async": True,
                        "lookup_timeout_s": 7.5,
                        "load_async": True,
                        "mamba_checkpoint_retention": "all",
                    },
                },
            ]
        },
    }


@pytest.mark.parametrize(
    "profile,limit,ttl,window,poll",
    [
        ("control", 64, 2, 0, False),
        ("uncapped", 0, 2, 0, False),
        ("ttl", 64, 5, 0, False),
        ("uncapped-ttl", 0, 5, 0, False),
        ("priority", 0, 5, 32, False),
        ("poll", 0, 5, 0, True),
        ("combined", 0, 5, 32, True),
    ],
)
def test_prefill_profile(profile, limit, ttl, window, poll):
    base = _config()
    output = subprocess.check_output(
        [sys.executable, str(TOOL), profile], input=json.dumps(base), text=True
    )
    cfg = KVTransferConfig(**json.loads(output))
    assert cfg.kv_load_failure_policy == "recompute"
    extra = cfg.kv_connector_extra_config
    assert extra["enable_transfer_polling"] is poll
    assert extra["lookup_ready_window"] == window
    assert extra["kv_ready_stats_interval_s"] == 30
    pd, store = extra["connectors"]
    assert pd == base["kv_connector_extra_config"]["connectors"][0]
    options = KVTransferConfig(**store).kv_connector_extra_config
    assert options["lookup_max_outstanding"] == limit
    assert options["lookup_prefetch_ttl_s"] == ttl
    assert options["lookup_timeout_s"] == 7.5
    assert options["lookup_stats_interval_s"] == 30
    assert "lookup_prefetch_limit" not in options


def test_reject_decode_config_without_echoing_input():
    cfg = _config()
    cfg["kv_connector_extra_config"]["connectors"][0]["kv_role"] = "kv_consumer"
    cfg["engine_id"] = "private-value"
    result = subprocess.run(
        [sys.executable, str(TOOL), "uncapped"],
        input=json.dumps(cfg),
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert not result.stdout
    assert "private-value" not in result.stderr
    assert "prefill" in result.stderr
