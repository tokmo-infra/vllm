# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist


@lru_cache(None)
def plan():
    b = Path("/opt/ds1214/experts.json").read_bytes()
    assert (
        hashlib.sha256(b).hexdigest()
        == "67b71cc0c598b4e686de8b37e36db2afa249386bd86fb8c5ba3891c3b2231147"
    )
    return json.loads(b)


class Replica:
    def __init__(self, layer, group, device):
        assert 0 <= layer < 40 and dist.get_world_size(group) == 16
        r = dist.get_rank(group)
        self.rank = r
        self.group = group
        self.width = 32
        layout = plan()[layer]
        assert len(layout) == 16 and all(
            len(set(row)) == len(row) == 32 for row in layout
        )
        table = []
        slots = [[] for _ in range(384)]
        for i, row in enumerate(layout):
            for j, e in enumerate(row):
                slots[e].append(32 * i + j)
        for e, opts in enumerate(slots):
            assert len(opts) in (1, 2, 4, 8, 16)
            ix = opts[r * len(opts) // 16]
            assert (
                layout[ix // 32][ix % 32] == e
                and ix // 32 * len(opts) // 16 == r * len(opts) // 16
            )
            table.append(ix)
        self.table = torch.tensor(table + [-1], dtype=torch.long, device=device)

        def reduced(div):
            lut = [-1] * 385
            load = [0] * 16
            for e in sorted(range(384), key=lambda e: (len(slots[e]), e)):
                opts = slots[e]
                n = max(1, len(opts) // div)
                for i in range(n):
                    choices = opts[i * len(opts) // n : (i + 1) * len(opts) // n]
                    ix = min(choices, key=lambda x: (load[x // 32], x % 32, x // 32))
                    load[ix // 32] += 1
                    if r * n // 16 == i:
                        lut[e] = ix
            assert all(
                layout[ix // 32][ix % 32] == e and ix >= 0
                for e, ix in enumerate(lut[:-1])
            )
            return torch.tensor(lut, dtype=torch.long, device=device)

        self.small = reduced(16)
        self.medium = reduced(4)
        self.row = layout[r]
        self.layer = layer

    def route(self, ids):
        n = ids.shape[0]
        lut = self.small if n <= 20 else self.medium if n <= 50 else self.table
        return lut[ids.long()]

    def grow(self, v):
        from contextlib import ExitStack

        from safetensors import safe_open

        assert v is not None and v.is_contiguous() and v.shape[0] == 24
        x = v.view(torch.uint8)
        out = torch.empty((32, *x.shape[1:]), dtype=torch.uint8, device="cpu")
        parts, suffix = {
            (4608, 2560): (("w1", "w3"), "weight"),
            (4608, 160): (("w1", "w3"), "scale"),
            (5120, 1152): (("w2",), "weight"),
            (5120, 72): (("w2",), "scale"),
        }[tuple(x.shape[1:])]
        with ExitStack() as ctx:
            handles = {}

            def read(e, dst):
                for part, sl in zip(parts, dst.chunk(len(parts), dim=0)):
                    key = f"layers.{self.layer}.ffn.experts.{e}.{part}.{suffix}"
                    path = index()[key]
                    if Path(path).name != path:
                        raise ValueError("invalid expert shard path")
                    if path not in handles:
                        handles[path] = ctx.enter_context(
                            safe_open("/model/" + path, framework="pt")
                        )
                    src = handles[path].get_tensor(key).view(torch.uint8)
                    assert src.shape == sl.shape
                    sl.copy_(src)

            read(self.rank * 24, out[0])
            assert torch.equal(out[0], x[0].cpu()), (
                self.rank,
                self.layer,
                parts,
                suffix,
            )
            for i, e in enumerate(self.row):
                read(e, out[i])
        return out.to(v.device).view(v.dtype)


@lru_cache(None)
def index():
    return json.loads(Path("/model/model.safetensors.index.json").read_text())[
        "weight_map"
    ]
