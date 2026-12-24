# SPDX-License-Identifier: Apache-2.0
"""EP8 only. Reuse fast256's bytewise graph reference and max-rank timing loop."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import moe_reference as base
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.model_executor.layers.fused_moe import glm53_moelab as ml


def gather(mode, x, sf, ids, prob, group, sizes):
    if ml.full(sizes):
        return ml.gather(mode, x, sf, ids, prob, group, sizes)
    return ml.wide_gather(mode, x, sf, ids, prob, group, sizes)


def stress(n, key, ex, layer, group, dtype):
    # Exercise both workspace limits and the independent (row, expert) oracle.
    m, rank = 8 * n, group.rank_in_group
    x = base.buf(n, 2048).random_(0, 256)
    sf = base.buf(n, 256).random_(32, 50).view(torch.float8_e4m3fn)
    p = torch.rand((n, 8), device="cuda").softmax(1)
    out = base.buf(m, 4096, dtype=torch.bfloat16)
    moves = base.rep.PLAN["layers"][key]
    rows, _ = base.rep.compile_rows(moves)
    lut = base.rep.local_map(rows, rank)
    slots = ex._local64[1][1].view(torch.int32).flatten()
    jobs = (
        (ex._replica[4] if moves else ex._local64[1][2]).view(torch.int32).view(-1, 4)
    )
    low = -(1 << 31)
    edge = [
        low,
        -1,
        0,
        287,
        288,
        1 << 30,
        (1 << 32) if dtype == torch.int64 else -2,
        moves[0][0] if moves else 1,
    ]
    # All pairs on rank 0 for native layer, with near-maximal tile fragmentation.
    cases = [list(range(36)) + [0] * (m * 8 - 36), edge * m]
    for raw in cases:
        ids = torch.tensor(
            raw[rank * n * 8 : (rank + 1) * n * 8], dtype=dtype, device="cuda"
        ).view(n, 8)
        a, s, _, i, prob = gather("packet_plan", x, sf, ids, p, group, [n] * 8)
        if s.numel() * s.element_size() != m * 256:
            raise RuntimeError("bad direct SF bytes")
        if not base._local_apply(
            ex, a, s, i, prob, layer.w13_weight, layer.w2_weight, out
        ):
            raise RuntimeError(f"direct rejected at {m}")
        expected = [
            lut[e * 16 + base.rep.bucket(j // 8, e)] if 0 <= e < 288 else 255
            for j, e in enumerate(raw)
        ]
        if i.flatten().tolist() != [e if low <= e <= 2147483647 else -1 for e in raw]:
            raise RuntimeError("packed IDs differ")
        if moves and ex._replica[3][: m * 8].tolist() != expected:
            raise RuntimeError("chosen mismatch")
        count, pairs = jobs[0, :2].tolist()
        if not (0 <= count < len(jobs) and 0 <= pairs <= m * 8):
            raise RuntimeError("plan overflow")
        actual = slots[:pairs].tolist()
        if sorted(actual) != [j for j, e in enumerate(expected) if e != 255]:
            raise RuntimeError("missing or duplicate slots")
        end = 0
        for e, off, size, _ in jobs[1 : 1 + count].tolist():
            if (
                off != end
                or not 1 <= size <= 64
                or off + size > pairs
                or any(expected[j] != e for j in actual[off : off + size])
            ):
                raise RuntimeError("invalid job assignment")
            end += size
        if end != pairs:
            raise RuntimeError("incomplete plan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--hist", type=Path)
    args = parser.parse_args()
    if args.hist is None:
        # Synthetic routing for correctness checks without production traces.
        hist = dict.fromkeys(base.rep.PLAN["layers"], [1.0] * 288)
    else:
        raw = args.hist.read_bytes()
        if hashlib.sha256(raw).hexdigest() != base.rep.PLAN["hist_sha256"]["swe"]:
            raise ValueError("unexpected route histogram")
        hist = json.loads(raw)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    if (
        int(os.environ["RANK"]) != rank
        or int(os.environ["WORLD_SIZE"]) != 8
        or torch.cuda.device_count() != 8
        or torch.cuda.get_device_capability() != (12, 0)
        or os.getenv("GLM53_C300_ROLE") != "d"
        or os.getenv("GLM_EP8_REPLICAS") != "1"
        or os.getenv("GLM_MOELAB", "off") != "off"
        or ml.wide_rows() != ml.WIDE
        or min(args.samples, args.replays) < 1
    ):
        raise RuntimeError(
            "requires SM120 EP8, replicas, all wide rows and initial mode off"
        )
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    control = dist.new_group(backend="gloo")
    comm = PyNcclCommunicator(control, torch.device("cuda", rank))
    if comm.disabled or not comm.available:
        raise RuntimeError("PyNccl unavailable")
    group = base.Group(comm, rank)
    # Change only the harness reference. Never patch the installed ml module.
    base.ml = SimpleNamespace(MODES=("off", "packet_plan"), gather=gather)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        bank = base.local_bank()
        for number in (3, 22):
            key = f"language_model.model.layers.{number}.mlp.experts"
            ex, layer = base.fake_layer(rank, key)
            ex._local64 = bank
            ex.quant_config = SimpleNamespace(_moelab="packet_plan")
            if hasattr(ex, "_replica") != bool(base.rep.PLAN["layers"][key]):
                raise RuntimeError("replica bind mismatch")
            for args.ids in ("int32", "int64"):
                for n in (100, 104, 108, 112, 80, 96):
                    if n > 96:
                        stress(n, key, ex, layer, group, getattr(torch, args.ids))
                    base.case(n, key, hist, ex, layer, group, control, args)
                    if not rank:
                        print(
                            f"PASS layer={number} ids={args.ids} n={n} "
                            f"m={8 * n} direct_sf={8 * n * 256}",
                            flush=True,
                        )
    torch.cuda.synchronize()
    dist.barrier(group=control)
    comm.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
