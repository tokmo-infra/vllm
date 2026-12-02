# SPDX-License-Identifier: Apache-2.0
"""Apply A019 short-page step plans without touching target block-table rows."""

from .binding import HISTORY, PAGE, PMU, Binding, Tile, ceildiv, pack_binding, unpack_binding
from .delta_stage import ShortTableWriter


class ShortWorker:
    def __init__(self, tables, parts, raw_slabs):
        self.writer = ShortTableWriter(tables)
        self.parts = parts
        self.slabs = raw_slabs
        self.warmup = {}
        if any(tables.block_sizes[gid] != PAGE for gid in parts):
            raise ValueError('Worker attention tables were not projected to 128')

    def strip(self, rows):
        return tuple([] if gid in self.parts else row for gid, row in enumerate(rows))

    def zero(self, zero):
        # Slabs are uint8 contiguous (row, bytes); the operation is on the
        # main CUDA stream, not a worker background thread.
        for gid, ids in zero.items():
            if len(ids) != len(set(ids)) or any(not 0 < p < self.parts[gid].rows for p in ids):
                raise ValueError('Invalid short tile zero list')
            if ids:
                import torch

                from vllm.utils.torch_utils import async_tensor_h2d

                slab = self.slabs[gid]
                idx = async_tensor_h2d(ids, device=slab.device, dtype=torch.int64)
                slab.index_fill_(0, idx, 0)

    def stage(self, runner, output):
        state = output.draft_short_step
        if state is None:
            if output.total_num_scheduled_tokens:
                state = self._warmup_state(runner, output)
            else:
                return
        _, batches, zero = state
        self.zero(zero)
        for req_id, (groups, history, writes) in batches.items():
            translated = []
            if groups.keys() != self.parts.keys():
                raise ValueError('Incomplete draft worker group coverage')
            for gid, wire in groups.items():
                snapshots = [unpack_binding(w) for w in wire]
                row = [0] * ceildiv(writes[1], PMU)
                lookup = {}
                for b in snapshots:
                    if row[b.col] or b.logical_id in lookup:
                        raise ValueError('Duplicate draft worker binding')
                    row[b.col] = b.logical_id
                    lookup[b.logical_id] = b
                translated.append((gid, self.parts[gid], row, lookup))
            index = runner.req_states.req_id_to_index[req_id]
            self.writer.stage(index, translated, history, writes)

    def _warmup_state(self, runner, out):
        # Warmup constructs fake logical IDs, unrelated to scheduler IDs.
        # Final warmup runs without connectors and uses small absolute positions.
        if not getattr(runner.kv_connector, '_disabled', False):
            raise RuntimeError('Short-page plans are mandatory outside native warmup')
        positions = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
        positions.update(zip(out.scheduled_cached_reqs.req_ids,
                             out.scheduled_cached_reqs.num_computed_tokens))
        out_rows = {}
        zero = {gid: [] for gid in self.parts}
        for req_id, count in out.num_scheduled_tokens.items():
            if not req_id.startswith(('_warmup_', '_v2_mixed_warmup')):
                raise RuntimeError('Real request is missing its short-page plan')
            index = runner.req_states.req_id_to_index[req_id]
            lo = positions[req_id]
            hi = lo + count + runner.vllm_config.num_lookahead_tokens
            # Reserve a disjoint bounded stride for warmup by reused worker index.
            stride = ceildiv(runner.max_num_tokens + runner.vllm_config.num_lookahead_tokens, PAGE)
            packs = {}
            for gid, part in self.parts.items():
                row_stride = min(stride, (part.rows - 1) // runner.max_num_reqs)
                if ceildiv(hi, PAGE) > row_stride:
                    raise ValueError('Short slab too small for native warmup')
                cols = []
                for col in range(ceildiv(hi, PMU)):
                    pos = col * PMU
                    tiles = [None] * (PMU // PAGE)
                    for sub in range(ceildiv(min(PMU, hi - pos), PAGE)):
                        pid = 1 + index * row_stride + col * (PMU // PAGE) + sub
                        tiles[sub] = Tile(pid, 1, True)
                        key = (gid, req_id, pid)
                        if key not in self.warmup:
                            zero[gid].append(pid)
                            self.warmup[key] = True
                    readable = pos, max(pos, min(pos + PMU, lo))
                    cols.append(pack_binding(Binding(gid, col + 1, col, 1,
                                                     tuple(tiles), readable)))
                packs[gid] = cols
            out_rows[req_id] = packs, (max(0, lo - HISTORY), lo), (lo, hi)
        return 0, out_rows, zero
