# SPDX-License-Identifier: Apache-2.0
"""A019 KVCacheManager and Scheduler short-page lifecycle hooks."""

from collections import defaultdict

from .binding import HISTORY, PMU, pack_binding
from .leases import DraftLeases, receive_spans, split


class ShortScheduler:
    def __init__(self, manager, rows):
        self.manager = manager
        cfg = manager.coordinator.kv_cache_config
        for gid in rows:
            group = cfg.kv_cache_groups[gid]
            spec = getattr(group.kv_cache_spec, 'first_spec', group.kv_cache_spec)
            geometry = spec.block_size, spec.sliding_window - 1
            if (geometry != (PMU, HISTORY) or not spec.is_draft
                    or not spec.prefix_cacheable or spec.extra_retained_tokens
                    or group.is_eagle_group or group.host_resident):
                raise ValueError(f'Unsupported short scheduler geometry: {gid}: {geometry}')
        self.leases = DraftLeases(rows, manager.block_pool)
        self.groups = tuple(rows)
        self.plans = {}
        self.seq = 0
        self.failed_receives = set()

    def prepare(self, req, new_hits, local, computed, scheduled_end, end, external):
        """Pre-admission: reserve for the rollback floor through full lookahead."""
        if external and scheduled_end != computed:
            raise ValueError('A019 short candidate requires asynchronous external loads')
        # A preemption may leave stale old-epoch output placeholders. Counting
        # them in this generation would ask for invalid, old-prefix history.
        flying = req.num_in_flight_tokens - req.num_stale_output_tokens
        floor = max(0, computed - flying)
        history = (max(0, floor - HISTORY), floor)
        writes = (floor, end)
        planned = receive_spans(local, computed) if external else split(history[0], end)
        by_col = {s.col: (s,) for s in planned}
        reserve = []
        for gid in self.groups:
            owned = self.manager.coordinator.single_type_managers[gid].req_to_blocks.get(
                req.request_id, ()
            )
            hits = new_hits[gid]
            known = tuple(owned) + tuple(hits)
            reserve.append((gid, [
                (col, known[col] if col < len(known) and not known[col].is_null else None,
                 spans)
                for col, spans in by_col.items()
            ]))
        if not self.leases.can_reserve(reserve):
            return None
        return by_col, history, writes, scheduled_end, external

    def commit(self, req_id, plan):
        by_col, history, writes, scheduled_end, external = plan
        bindings, zero, refs, receive = {}, {}, [], []
        for gid, blocks in enumerate(self.manager.coordinator.get_blocks(req_id)):
            if gid not in self.groups:
                continue
            zero[gid], bindings[gid] = [], []
            for col, spans in by_col.items():
                b = blocks[col]
                if b.is_null:
                    raise ValueError('Binding plan covers a null logical block')
                fresh = self.leases.reserve(gid, col, b, spans)
                zero[gid].extend(fresh)
                entry = self.leases.entries[b.block_id]
                refs.append(b)
                span = spans[0]
                if external:
                    receive.append((gid, b, span))
                    continue
                h0, h1 = max(span.lo, history[0]), min(span.hi, history[1])
                if h0 < h1:
                    self.leases.read(gid, b, col, h0, h1)
                w0, w1 = max(span.lo, writes[0]), min(span.hi, writes[1])
                # A hashed column is immutable; in-flight speculative retry can
                # only touch unhashed positions. No DMA job targets such a column.
                live_write = w0 < w1
                if b.block_hash is not None and live_write:
                    raise ValueError('Draft write into a cached prefix needs CoW')
                bindings[gid].append(pack_binding(entry.snapshot(write=live_write)))
                actual_hi = min(span.hi, scheduled_end)
                if span.lo < actual_hi and live_write:
                    if entry.hi == entry.lo:
                        entry.lo = span.lo
                    entry.hi = max(entry.hi, actual_hi)
        if external:
            self.leases.arm_receive(req_id, receive)
        self.plans[req_id] = (bindings, zero, tuple(refs), history, writes, external)

    def make_step(self, req_ids):
        """Take native GPU refs independent of live request and Store references."""
        stage, zero, refs = {}, defaultdict(list), []
        plans, self.plans = self.plans, {}
        for req, (bindings, zeros, blocks, history, writes, external) in plans.items():
            # Load job memory must be cleared even when it is scheduled without
            # a forward. Preempted, undispatched requests need no GPU staging.
            if external or req in req_ids:
                for gid, ids in zeros.items():
                    zero[gid].extend(ids)
            if req in req_ids:
                if external:
                    raise RuntimeError('Short-page receive cannot share its forward')
                stage[req] = (bindings, history, writes)
                refs.extend(blocks)
        if req_ids != stage.keys():
            raise RuntimeError('Missing short page plan for scheduled request')
        seq = 0
        if refs:
            self.seq += 1
            seq = self.seq
            self.leases.pin_step(seq, refs)
        return seq, stage, dict(zero)

    def settle(self, step, output):
        step_id = step[0] if step is not None else 0
        if step_id:
            self.leases.finish_step(step_id)
        if output:
            self.failed_receives.update(set(output.failed_recving or ()) & self.leases.recv.keys())
            for req_id in output.finished_recving or ():
                generation = self.leases.receive_generation(req_id)
                if generation is None:
                    continue
                self.leases.settle_receive(
                    req_id, generation, success=req_id not in self.failed_receives,
                )
                self.failed_receives.discard(req_id)

    def describe(self, gid, ids, *, receive=False, first_col=0, cached_only=False):
        if cached_only:
            ids = [bid if bid and self.manager.block_pool.blocks[bid].block_hash is not None
                   else 0 for bid in ids]
        return self.leases.snapshot_io(gid, ids, receive=receive, first_col=first_col)

    def bind_store_jobs(self, multi_meta, store_groups):
        # A019 MultiConnector builds child metadata and takes all save pins
        # before returning. Use the pinned block list in each ReqMeta, not the
        # current request's table, which can change before the job runs.
        for child in multi_meta.metadata:
            for m in getattr(child, 'requests', ()):
                loading = m.load_spec is not None and m.load_spec.can_load
                if not loading and not m.can_save:
                    continue
                if loading and m.can_save:
                    raise ValueError('Short Store requires separate async load and save')
                lease = (self.leases.receive_generation(m.req_id) if loading
                         else m.store_job_id)
                if lease is None:
                    if loading:
                        raise ValueError('Missing native short Store receive lease')
                    continue  # Only Mamba can contribute a boundary-only save.
                m.draft_short_lease = lease
                m.draft_short_bindings = {
                    gid: self.describe(gid, m.block_ids[i], receive=loading)
                    for i, gid in enumerate(store_groups) if gid in self.groups
                }
