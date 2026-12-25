# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run a DS1214 role, or pass other arguments directly to vllm-rs."""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory

ROLES = ("p", "d0", "d1")


def command(role):
    env = os.environ
    p = role == "p"
    kind = "prefill" if p else "decode"
    address = str(IPv4Address(env["LOCAL_IP"]))
    leader = address if p else str(IPv4Address(env["D0_IP"]))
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
        "GLOO_SOCKET_IFNAME": env["NET_IF"],
        "NCCL_IB_TC": "106",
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
            UCX_IB_TRAFFIC_CLASS="106",
            MC_IB_TC="106",
            MC_MAX_MR_SIZE="4294967296",
            MC_GID_INDEX="3",
        )
    else:
        settings.update(
            VLLM_RS_REQUEST_WORKER_THREADS="8",
            NCCL_DEBUG="WARN",
            VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB="256",
        )
    return ["vllm-rs", *args], settings


def write_store(directory):
    master = IPv4Address(os.environ.get("P_IP", os.environ["LOCAL_IP"]))
    store = {
        "metadata_server": "P2PHANDSHAKE",
        "mode": "standalone-store",
        "master_server_address": f"{master}:58617",
        "protocol": "rdma",
        "global_segment_size": 0,
        "local_buffer_size": 1073741824,
        "device_name": os.environ["KV_HCA"].split(":", 1)[0],
        "enable_offload": False,
    }
    path = Path(directory) / "store.json"
    with path.open("x") as f:
        os.fchmod(f.fileno(), 0o600)
        json.dump(store, f)
    return str(path), store


def main():
    args = sys.argv[1:]
    if not args or args[0] not in (*ROLES, "--dry-run"):
        os.execvp("vllm-rs", ["vllm-rs", *args])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--dry-run", action="store_true", help="print launch JSON")
    ns = parser.parse_args(args)
    # On exec the private directory survives for the workers; previews clean it up.
    with (
        TemporaryDirectory(prefix="ds1214-", dir="/tmp")
        if ns.role == "p"
        else nullcontext()
    ) as directory:
        store = None
        try:
            argv, settings = command(ns.role)
            if directory:
                settings["MOONCAKE_CONFIG_PATH"], store = write_store(directory)
        except KeyError as exc:
            parser.error(f"missing environment variable: {exc.args[0]}")
        except ValueError as exc:
            parser.error(str(exc))
        if ns.dry_run:
            print(json.dumps({"argv": argv, "env": settings, "store": store}))
            return
        os.execvpe(argv[0], argv, {**os.environ, **settings})


if __name__ == "__main__":
    main()
