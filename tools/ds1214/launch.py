# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Render the unified image invocation; only --run starts a container."""

import argparse
import os
import shlex
import subprocess


def command(role):
    env = os.environ
    p = role == "p"
    keys = ["LOCAL_IP", "NET_IF", "HCAS", "KV_HCA"]
    if p:
        for key in ("P_IP", "DS1214_CAKE_TRANSPORT", "DS1214_FUSED_STAGE"):
            if key in env:
                keys.append(key)
    else:
        keys.append("D0_IP")
    devices = env["P_GPUS"] if p else env.get("D_GPUS")
    if devices == "":
        raise ValueError("GPU device list cannot be empty")
    gpus = f'"device={devices}"' if devices is not None else "all"
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        "ds1214-" + role,
        "--network",
        "host",
        "--gpus",
        gpus,
        "--device",
        "/dev/infiniband",
        "--shm-size",
        "64g",
        "--memory",
        "384g",
        "--memory-swap",
        "384g",
        "--ulimit",
        "memlock=-1:-1",
    ]
    for key in keys:
        cmd.extend(["-e", f"{key}={env[key]}"])
    return cmd + ["-v", env["MODEL_DIR"] + ":/model:ro", env["IMAGE"], role]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("p", "d0", "d1"))
    parser.add_argument("--run", action="store_true")
    ns = parser.parse_args()
    try:
        cmd = command(ns.role)
    except KeyError as exc:
        parser.error(f"missing environment variable: {exc.args[0]}")
    except ValueError as exc:
        parser.error(str(exc))
    if ns.run:
        subprocess.run(cmd, check=True)
    else:
        print(shlex.join(cmd))
