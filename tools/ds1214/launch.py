# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Render the unified image invocation; only --run starts a container."""

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path


def command(role):
    env = os.environ
    p = role == "p"
    kind = "prefill" if p else "decode"
    address = env["LOCAL_IP"]
    leader = address if p else env["D0_IP"]
    profile = Path(__file__).with_name(kind + ".json").read_text()
    args = [
        json.dumps(x, separators=(",", ":")) if isinstance(x, dict) else x
        for x in json.loads(profile.replace("{leader}", leader))
    ]
    if role == "d1":
        args[2:2] = ["--headless", "--data-parallel-start-rank", "8"]
    if role == "d0" and address != leader:
        raise ValueError("D0_IP must be local on the decode leader")
    settings = {
        "DS1214_ROLE": kind,
        "DS1214_KV_LAYOUT": "fp4",
        "DS1214_NO_SPLIT": "1",
        "VLLM_HOST_IP": address,
        "VLLM_NIXL_SIDE_CHANNEL_HOST": address,
        "VLLM_NIXL_SIDE_CHANNEL_PORT": "28700",
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128" if p else "256",
        "NCCL_SOCKET_IFNAME": "=" + env["NET_IF"],
        "NCCL_IB_HCA": "=" + env["HCAS"],
        "NCCL_IB_GID_INDEX": "3",
        "NCCL_CUMEM_ENABLE": "1",
        "UCX_NET_DEVICES": env["KV_HCA"],
        "UCX_TLS": "rc_v,sm,self,cuda_copy,cuda_ipc",
        "UCX_IB_GID_INDEX": "3",
        "UCX_IB_GPU_DIRECT_RDMA": "yes",
        "UCX_RC_ECE": "0",
        "UCX_IB_MLX5_DEVX": "no",
        "UCX_IB_ROCE_REACHABILITY_MODE": "all",
        "NIXL_UCX_SGL_ENABLE": "0",
    }
    mounts = [env["MODEL_DIR"] + ":/model:ro", env["CACHE_DIR"] + ":/root/.cache"]
    if p:
        transport = env.get("DS1214_CAKE_TRANSPORT", "all_gin")
        if transport not in ("all_lsa", "all_gin"):
            raise ValueError("Use all_lsa on a verified peer group or all_gin")
        settings.update(
            DS1214_CAKE_TRANSPORT=transport,
            DS1214_FUSED_STAGE=env.get("DS1214_FUSED_STAGE", "1"),
            VLLM_USE_BREAKABLE_CUDAGRAPH="1",
            NCCL_IB_MERGE_NICS="0",
            NCCL_CROSS_NIC="2",
            NCCL_GIN_TYPE="2",
            TORCH_DIST_USE_NCCL2="0",
            NCCL_IB_TC="106",
            UCX_IB_TRAFFIC_CLASS="106",
            GLOO_SOCKET_IFNAME=env["NET_IF"],
            MOONCAKE_CONFIG_PATH="/cfg/store.json",
            MC_IB_TC="106",
            MC_MAX_MR_SIZE="4294967296",
            MC_GID_INDEX="3",
        )
        mounts.append(env["STORE_FILE"] + ":/cfg/store.json:ro")
    else:
        settings.update(
            GLOO_SOCKET_IFNAME=env["NET_IF"],
            NCCL_IB_TC="106",
            VLLM_RS_REQUEST_WORKER_THREADS="8",
            NCCL_DEBUG="WARN",
            VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB="256",
        )
    gpus = '"device=' + env["P_GPUS"] + '"' if p else "all"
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
    for key, value in settings.items():
        cmd.extend(["-e", key + "=" + value])
    for mount in mounts:
        cmd.extend(["-v", mount])
    return cmd + [env["IMAGE"], *args]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("p", "d0", "d1"))
    parser.add_argument("--run", action="store_true")
    ns = parser.parse_args()
    cmd = command(ns.role)
    if ns.run:
        subprocess.run(cmd, check=True)
    else:
        print(shlex.join(cmd))
