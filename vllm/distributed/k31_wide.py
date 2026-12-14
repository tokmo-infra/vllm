# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3.1 lab decoder with two eight-GPU NVLink groups and one RoCE peer per GPU."""

import functools
import os

import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group
from vllm.distributed.hierarchical_mega_moe import HierarchicalGroups
from vllm.distributed.megamoe_rdma_ops import pack_fixed, stage_mxfp8
from vllm.distributed.roce.transport import VerbsTransport

H, E = 3584, 896
SHAPES = (
    4,
    8,
    16,
    24,
    32,
    40,
    48,
    60,
    70,
    80,
    90,
    100,
    110,
    120,
    130,
    140,
    160,
    192,
    256,
)


class Rails:
    def __init__(self, groups, n, qps, reverse=0, option=0):
        self.n = n
        node = groups.topology.node
        self.links = []
        self.eps = []
        self.ids = {}
        for i in range(n):
            hc = tuple(
                "mlx5_" + str(int(s) ^ i ^ (reverse == 1)) + ":1"
                for s in os.environ["K31_HCAS"].split(",")
            )
            tr = VerbsTransport(
                groups,
                hcas=hc,
                gid_index=3,
                qps=qps,
                traffic_class=106,
                timeout_seconds=45,
                host_staging=(reverse == 3 or (reverse == 2 and node == 0)),
                copy_self=False,
            )
            self.links.append(tr)
            ep = tr.endpoint.peers[1 - node]
            if option:
                ep.fixed_pair(bool(option & 1), bool(option & 2))
            if n == 2:
                ep.stripe(i)
            self.eps.append(ep)

    def plan(self, t):
        slot = self.links[0].plan(t, H, 3824, torch.bfloat16, "bfloat16")[0]
        for v in (slot.dispatch, slot.returning):
            self.ids[v.id] = [v.id]
            for tr in self.links[1:]:
                meta = tr.endpoint.register_job(
                    v.send.data_ptr(),
                    v.receive.data_ptr(),
                    v.regions[0].numel(),
                    v.send.numel() * v.send.element_size() // 2,
                    v.send[0].numel() * v.send.element_size(),
                )
                tr.endpoint.connect_job(meta["id"], tr._peers(meta))
                self.ids[v.id].append(meta["id"])
        return slot.dispatch, slot.returning

    def post(self, v):
        s = torch.cuda.current_stream().cuda_stream
        for ep, idx in zip(self.eps, self.ids[v.id]):
            ep.submit(idx, s, 0)

    def wait(self, v):
        s = torch.cuda.current_stream().cuda_stream
        for ep, idx in zip(self.eps, self.ids[v.id]):
            ep.wait(idx, s, 0)

    def close(self):
        for tr in reversed(self.links):
            tr.close()


def stage(q, z, rows):
    stage_mxfp8(
        z[:, :3696],
        z[:, 3696:3760].view(torch.float32),
        z[:, 3760:].view(torch.int32),
        q.x[rows],
        q.x_sf[rows],
        q.topk_idx[rows],
        q.topk_weights[rows],
    )


@functools.cache
def setup():
    ep = get_ep_group()
    if ep.world_size != 16:
        raise ValueError("K3.1 RoCE requires a 16-rank expert group")
    rank = dist.get_rank(ep.device_group)
    node = rank // 8
    hosts = os.environ["K31_EP16_HOSTS"].split(",")
    if (
        len(hosts) != 2
        or len(set(hosts)) != 2
        or os.environ["VLLM_HOST_IP"] != hosts[node]
    ):
        raise ValueError("K31_EP16_HOSTS must list the two EP hosts in rank order")
    groups = HierarchicalGroups.create(
        dist.get_process_group_ranks(ep.device_group),
        [j // 8 for j in range(16)],
        rank,
        "nccl",
        ep.device_group,
    )
    device = torch.device("cuda", torch.accelerator.current_device_index())
    tables = groups.topology.tables(device)
    link = Rails(groups, 1, 1, 0, 3)
    for cap in SHAPES:
        link.plan(cap)
    return groups, tables, link


def launch(m, x, g, i, padding, shared, dg, q):
    groups, tables, link = setup()
    assert not m.has_fused_shared_experts and m.num_experts == E and m.top_k == 16
    assert m.weight_format.kernel == "fp8_fp4_mega_moe"
    rows = x.size(0)
    from vllm.forward_context import get_forward_context, is_forward_context_available

    # A captured graph has the same padded shape on every EP rank. During
    # eager execution use the synchronized DP maximum, including idle ranks.
    if torch.cuda.is_current_stream_capturing():
        need = rows
    else:
        meta = (
            get_forward_context().dp_metadata
            if is_forward_context_available()
            else None
        )
        if meta is None:
            need = m.max_num_tokens
        else:
            need = (int(meta.num_tokens_across_dp_cpu.max()) + 7) // 8
    t = next(size for size in SHAPES if size >= need)
    assert rows <= t <= m.max_num_tokens and x.size(1) == H, (rows, t, m.max_num_tokens)
    if padding is not None:
        i = i.masked_fill(padding.reshape(-1, 1), -1)
    if rows < t:
        pad = torch.nn.functional.pad
        x = pad(x, (0, 0, 0, t - rows))
        g = pad(g, (0, 0, 0, t - rows))
        i = pad(i, (0, 0, 0, t - rows), value=-1)
    a, b = link.plan(t)
    node = groups.topology.node
    near = slice(node * t, (node + 1) * t)
    far = slice((1 - node) * t, (2 - node) * t)
    pack_fixed(x, g, i, tables, E, 16, "mxfp8", out=a.send)
    link.post(a)
    stage(q, a.send[near], near)
    link.wait(a)
    stage(q, a.receive[far], far)
    dg.fp8_fp4_mega_moe(
        b.send, m.l1_weights, m.l2_weights, q, fast_math=m.fast_math, **m._kernel_kwargs
    )
    link.post(b)
    y = shared(x[:rows]) if shared is not None else None
    link.wait(b)
    z = b.send[near][:rows] + b.receive[far][:rows]
    return z if y is None else z.add_(y)
