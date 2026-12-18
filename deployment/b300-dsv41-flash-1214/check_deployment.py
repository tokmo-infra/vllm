# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check a Flash 1214 plan, including the Rust/Python CLI boundary."""

import json
import shlex
import sys
from pathlib import Path

MODEL = "deepseek-v4.1-flash-1214"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def option(args, flag):
    require(args.count(flag) == 1, f"expected one {flag}")
    index = args.index(flag) + 1
    require(index < len(args), f"missing value for {flag}")
    return args[index]


def check(plan):
    engines = [row for row in plan.values() if row["gpus"]]
    require(len(engines) == 5, "expected four prefill groups and one decoder")
    images = {row["image"] for row in engines}
    require(len(images) == 1, "prefill and decode image IDs differ")
    require(next(iter(images)).startswith("sha256:"), "unversioned engine")
    for i in range(4):
        row = plan[f"ds41-1214-p{i}"]
        args = shlex.split(row["args"][-1].replace("\\\n", " "))
        for flag in ("--no-async-scheduling", "--disable-nccl-for-dp-synchronization"):
            require(args.count(flag) == 1, f"p{i} requires {flag}")
        require("lookup_prefetch_limit" not in str(row["env"]), "prefetch override")

    args = plan["ds41-1214-d0"]["args"]
    require(args.count("--") == 1, "expected explicit Python arguments")
    boundary = args.index("--")
    require(option(args[:boundary], "--served-model-name") == MODEL, "frontend name")
    python = args[boundary + 1 :]
    require(option(python, "--served-model-name") == MODEL, "Python name")
    kv = json.loads(option(python, "--kv-transfer-config"))
    require(kv["kv_role"] == "kv_consumer", "decoder role")
    spec = json.loads(option(python, "--speculative-config"))
    require(spec["method"] == "dspark", "draft method")
    require(spec["num_speculative_tokens"] == 5, "draft length")
    require(spec["enable_adaptive_verification"] is False, "adaptive verification")
    require("install.py" not in str(args), "external decoder patch")
    return next(iter(images))


if __name__ == "__main__":
    print(check(json.loads(Path(sys.argv[1]).read_bytes())))
