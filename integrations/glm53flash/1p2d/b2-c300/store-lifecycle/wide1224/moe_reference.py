# SPDX-License-Identifier: Apache-2.0
"""Isolated torchrun on an idle EP8. Synthetic dispatch -> actual adapter -> BF16 RS."""

import ctypes as ct
import json
import statistics as st
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from vllm.model_executor.layers.fused_moe import glm53_moelab as ml
from vllm.model_executor.layers.fused_moe import glm53_replicas as rep
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
    _local_apply,
)
from vllm.model_executor.layers.fused_moe.utils import restore_dispatched_scale_layout


def buf(*dims, dtype=torch.uint8):
    return torch.empty(dims, dtype=dtype, device="cuda")


def fake_layer(rank, key):
    torch.cuda.manual_seed(123 + rank)
    weights = [buf(36, 4096, k).random_(0, 256) for k in (2048, 1024)]
    scales = [
        buf(36, 4096, k).random_(32, 50).view(torch.float8_e4m3fn) for k in (256, 128)
    ]
    serial = torch.arange(36, device="cuda", dtype=torch.float32) + 36 * rank
    ex = SimpleNamespace(
        ep_rank=rank,
        ep_size=8,
        _local64=True,
        w1_scale=scales[0],
        w2_scale=scales[1],
        a1_gscale=serial * 0 + 32,
        g1_alphas=0.003 + serial * 1e-6,
        g2_alphas=0.002 + serial * 1e-6,
        _local_a2=24 + serial / 24,
    )
    layer = SimpleNamespace(layer_name=key, w13_weight=weights[0], w2_weight=weights[1])

    def broadcast(tensor, src):
        dist.broadcast(tensor, src)
        return tensor

    group = SimpleNamespace(
        rank_in_group=rank,
        world_size=8,
        broadcast=broadcast,
        cpu_group=dist.new_group(backend="gloo"),
    )
    with patch("vllm.distributed.get_ep_group", return_value=group):
        rep.bind(ex, layer)
    return ex, layer


class Group:
    """Same grouped PyNCCL calls as the uniform non-symmetric communicator."""

    def __init__(self, comm, rank):
        self.comm, self.rank_in_group = comm, rank

    def all_gatherv(self, src, dim, sizes):
        many = isinstance(src, list)
        inputs = src if many else [src]
        out = [v.new_empty((sum(sizes), *v.shape[1:])) for v in inputs]
        if many:
            self.comm.group_start()
        for dst, inp in zip(out, inputs):
            self.comm.all_gather(dst, inp)
        if many:
            self.comm.group_end()
        return out if many else out[0]


def local_bank():
    fn = ct.CDLL("/opt/glm53-c300/local_sm120.so").run_local
    fn.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    return fn, [
        buf(896, 256),
        buf(7168, 4),
        buf(149, 16),
        buf(7168, 1024),
        buf(7168, 128),
        buf(7168, 8192),
    ]


def case(n, key, hist, ex, layer, group, control, args):
    rank = group.rank_in_group
    stream = torch.cuda.current_stream()
    torch.cuda.manual_seed(1223 + rank)
    x = buf(n, 2048).random_(0, 256)
    sf = buf(n, 256).random_(32, 50).view(torch.float8_e4m3fn)
    ids = buf(n, 8, dtype=getattr(torch, args.ids)).fill_(-1)
    prob = torch.rand((n, 8), device="cuda").softmax(dim=-1)
    sizes = [n] * 8
    routes = torch.tensor(hist[key], device="cuda", dtype=torch.float32).expand(n, -1)
    hot = list(dict.fromkeys(e for e, _, _ in rep.PLAN["layers"][key]))
    hot.extend(e for e in range(288) if e not in hot)
    samples = [
        torch.tensor(hot[:8], device="cuda").expand(n, 8),
        torch.arange(8, device="cuda").expand(n, 8),
        torch.full_like(ids, -1),
        torch.full_like(ids, 288),
        torch.multinomial(routes, 8, replacement=False),
    ]
    ids.copy_(samples[-1])
    graphs, outputs = {}, {}
    for mode in ml.MODES:
        ex.quant_config._moelab = mode
        local = buf(n * 8, 4096, dtype=torch.bfloat16)
        reduced = buf(n, 4096, dtype=torch.bfloat16)

        def run(mode=mode, local=local, reduced=reduced):
            if mode == "off":
                a, p, i, s = group.all_gatherv([x, prob, ids, sf], 0, sizes)
                s = restore_dispatched_scale_layout(s, "nvfp4", True)
            else:
                a, s, _, i, p = ml.gather(mode, x, sf, ids, prob, group, sizes)
            if not _local_apply(
                ex, a, s, i, p, layer.w13_weight, layer.w2_weight, local
            ):
                raise RuntimeError("unexpected fallback")
            group.comm.reduce_scatter(reduced, local)
            return a, s, i, p

        for _ in range(4):
            run()
        stream.synchronize()
        dist.barrier(group=control)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            views = run()
        graphs[mode] = g
        outputs[mode] = local, reduced, views

    for idx, sample in enumerate(samples):
        ids.copy_(sample)
        x.random_(0, 256)
        sf.view(torch.uint8).random_(32, 50)
        prob.copy_(torch.rand_like(prob).softmax(dim=1))
        owners = {}
        for mode, g in graphs.items():
            g.replay()
            if hasattr(ex, "_replica"):
                owners[mode] = ex._replica[3][: n * 8 * 8].clone()
        ref, rs, (a, _, i, p) = outputs["off"]
        raw = group.all_gatherv(sf.view(torch.uint8), 0, sizes)
        errors = []
        for mode in ml.MODES[1:]:
            local, reduced, (ax, sx, ix, px) = outputs[mode]
            if owners and not torch.equal(owners[mode], owners["off"]):
                errors.append((rank, idx, mode, "physical slot"))
            for label, v, expected in [
                ("x", ax, a),
                ("sf", sx.flatten(1), raw),
                ("ids", ix, i.int()),
                ("prob", px, p),
                ("local", local, ref),
                ("rs", reduced, rs),
            ]:
                if not torch.equal(v.view(torch.uint8), expected.view(torch.uint8)):
                    errors.append((rank, idx, mode, label))
        if not torch.isfinite(rs).all().item() or (
            idx in (2, 3) and rs.count_nonzero().item()
        ):
            errors.append((rank, idx, "baseline", "invalid RS"))
        peers = [None] * 8
        dist.all_gather_object(peers, errors, group=control)
        if any(peers):
            raise RuntimeError(peers)

    times = {m: [] for m in graphs}
    for j in range(args.samples):
        # Change the route mix per round; share it across all modes.
        ids.copy_(torch.multinomial(routes, 8, replacement=False))
        order = ml.MODES if j % 2 == 0 else ml.MODES[::-1]
        for mode in order:
            g = graphs[mode]
            g.replay()
            stream.synchronize()
            dist.barrier(group=control)
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(args.replays):
                g.replay()
            b.record()
            b.synchronize()
            t = torch.tensor(
                a.elapsed_time(b) * 1000 / args.replays, dtype=torch.float64
            )
            dist.all_reduce(t, dist.ReduceOp.MAX, group=control)
            times[mode].append(t.item())
    if not rank:
        print(
            json.dumps(
                dict(
                    layer=key,
                    n=n,
                    ids=args.ids,
                    checked=len(samples),
                    median_us={m: st.median(v) for m, v in times.items()},
                    max_rank_us=times,
                )
            ),
            flush=True,
        )
    stream.synchronize()
    dist.barrier(group=control)
    for g in graphs.values():
        g.reset()
