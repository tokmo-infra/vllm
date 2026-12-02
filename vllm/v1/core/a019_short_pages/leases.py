# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned physical pages backed by native A019 logical references."""

from collections import defaultdict
from dataclasses import dataclass, field
import heapq

from .binding import HISTORY, PAGE, PMU, Binding, Tile, ceildiv, pack_binding


@dataclass
class Entry:
    group: int
    block: object
    col: int
    generation: int
    tiles: dict[int, Tile] = field(default_factory=dict)
    # GPU reads may follow this span on the same stream. External reads still
    # require the producing CUDA event or a scheduler output completion fence.
    lo: int = 0
    hi: int = 0
    pending_receive: tuple[int, int] | None = None

    def snapshot(self, *, write=False):
        return Binding(
            self.group, self.block.block_id, self.col, self.generation,
            tuple(
                None if (t := self.tiles.get(i)) is None else
                Tile(t.physical_id, t.generation, write)
                for i in range(PMU // PAGE)
            ),
            (self.lo, self.hi),
        )


@dataclass(frozen=True)
class Span:
    col: int
    lo: int
    hi: int
    receive: bool = False


def split(lo, hi, *, receive=False):
    if not 0 <= lo <= hi:
        raise ValueError('Invalid absolute draft span')
    return [Span(col, max(lo, col * PMU), min(hi, (col + 1) * PMU), receive)
            for col in range(lo // PMU, ceildiv(hi, PMU))] if lo < hi else []


def receive_spans(local, cutoff):
    """N−1 live ∪ prefix checkpoint suffix, excluding certified local columns."""
    out = []
    for span in split(max(0, cutoff - HISTORY), cutoff, receive=True):
        hi = span.hi
        if hi <= local:
            continue
        lo = min(span.lo, hi - HISTORY) if hi % PMU == 0 else span.lo
        if lo < local:
            # The two sources meet at a logical boundary on this A019 ABI.
            raise ValueError('Short draft receive requires a whole-PMU local hit')
        out.append(Span(span.col, lo, hi, True))
    return out


class DraftLeases:
    """Reference counts are native block references, not request counters.

    ID reuse evicts the backing/old hash as a unit. Store and PD may keep old
    native refs beyond request lifetime. No physical descriptor can outlive
    the corresponding native ref. GPU-only references use unique step IDs.
    """

    def __init__(self, row_counts, pool):
        self.rows = dict(row_counts)
        if not self.rows or any(n < 2 for n in self.rows.values()):
            raise ValueError('Invalid physical short pool capacities')
        self.pool = pool
        self.entries = {}
        self.free = {g: list(range(1, n)) for g, n in self.rows.items()}
        self.epoch = 0
        self.steps = {}
        self.recv = {}
        for gid in self.rows:
            owner = pool.short_pools[gid]
            if owner.retire_mapping is not None:
                raise RuntimeError('Short pool already has a lifetime owner')
            owner.retire_mapping = self.on_reuse

    def _epoch(self):
        self.epoch += 1
        return self.epoch

    def _drop(self, bid):
        entry = self.entries.pop(bid)
        for t in entry.tiles.values():
            heapq.heappush(self.free[entry.group], t.physical_id)

    def on_reuse(self, block):
        if (e := self.entries.get(block.block_id)) is not None:
            if e.block is not block or e.pending_receive is not None:
                raise RuntimeError('Cannot retire an owned short receive generation')
            self._drop(block.block_id)

    def sweep(self):
        # Ref0 uncached blocks are never read again. Cached full blocks need
        # exactly the 2047 suffix; do not free more while references are live.
        for bid, e in tuple(self.entries.items()):
            if e.block.ref_cnt or bid in e.block.pool._reuse_watchers:
                continue
            if e.pending_receive is not None:
                raise RuntimeError('A019 released an unsettled short receive')
            if e.block.block_hash is None:
                self._drop(bid)
                continue
            boundary = (e.col + 1) * PMU
            left = boundary - HISTORY
            if not e.lo <= left < boundary <= e.hi:
                self.pool.evict_blocks({bid})
                continue
            for sub, tile in tuple(e.tiles.items()):
                if e.col * PMU + (sub + 1) * PAGE <= left:
                    heapq.heappush(self.free[e.group], tile.physical_id)
                    del e.tiles[sub]
            e.lo, e.hi = left, boundary

    def can_reserve(self, requests, *, protect=()):
        """Preflight both slabs before native allocation mutates ownership.

        requests: [(gid, [(column, current/native hit block or None, spans)])].
        The second pass may evict only ref0 APC entries not used by this call.
        """
        self.sweep()
        cost = defaultdict(int)
        keep = set(protect)
        for gid, columns in requests:
            for col, block, spans in columns:
                e = self.entries.get(block.block_id) if block is not None else None
                if block is not None:
                    keep.add(block.block_id)
                if e is not None and (e.col, e.group) != (col, gid):
                    raise ValueError('Short page hit refers to a different column')
                needed = self._tiles(col, spans)
                cost[gid] += len(needed - (e.tiles.keys() if e else set()))
        victims = defaultdict(list)
        for gid, need in cost.items():
            avail = len(self.free[gid])
            if avail >= need:
                continue
            # Native queue order preserves priority rather than guessing LRU
            # from dictionary insertion order.
            for b in self.pool.short_pools[gid].free_block_queue.get_all_free_blocks():
                e = self.entries.get(b.block_id)
                if (b.block_id in keep or e is None or e.group != gid
                        or b.block_id in b.pool._reuse_watchers):
                    continue
                if b.ref_cnt:
                    raise RuntimeError('Referenced short block is in free queue')
                victims[gid].append(b.block_id)
                avail += len(e.tiles)
                if avail >= need:
                    break
            if avail < need:
                return False
        for bids in victims.values():
            self.pool.evict_blocks(set(bids))
        return True

    @staticmethod
    def _tiles(col, spans):
        return {t - col * (PMU // PAGE) for s in spans
                for t in range(s.lo // PAGE, ceildiv(s.hi, PAGE))}

    def reserve(self, gid, col, block, spans):
        """Commit a preflighted column, returning fresh IDs requiring zeroing."""
        if (not block.ref_cnt or block.is_null
                or block.pool is not self.pool.short_pools[gid]):
            raise ValueError('Missing native ownership for short draft tiles')
        if any(s.col != col or not col * PMU <= s.lo < s.hi <= (col + 1) * PMU
               for s in spans):
            raise ValueError('Short page span crosses PMU')
        bid = block.block_id
        if bid not in self.entries:
            e = Entry(gid, block, col, self._epoch(), lo=col * PMU, hi=col * PMU)
            self.entries[bid] = e
        e = self.entries[bid]
        if (e.group, e.col) != (gid, col) or e.block is not block:
            raise ValueError('Logical short draft lease does not own this column')
        new_ids = []
        for sub in sorted(self._tiles(col, spans) - e.tiles.keys()):
            pid = heapq.heappop(self.free[gid])
            e.tiles[sub] = Tile(pid, self._epoch(), True)
            new_ids.append(pid)
        return new_ids

    def _checked(self, gid, block, col):
        e = self.entries.get(block.block_id)
        if (not block.ref_cnt or e is None or e.block is not block
                or (e.group, e.col) != (gid, col)):
            raise ValueError('Short draft generation has no current native reference')
        return e

    def read(self, gid, block, col, lo, hi):
        e = self._checked(gid, block, col)
        if e.pending_receive is not None or not e.lo <= lo < hi <= e.hi:
            raise ValueError('Short draft read has no completed/ordered coverage')
        self._require_tiles(e, lo, hi)
        return e.snapshot()

    @staticmethod
    def _require_tiles(e, lo, hi):
        if not e.col * PMU <= lo < hi <= (e.col + 1) * PMU:
            raise ValueError('Short draft interval escapes its PMU')
        if not DraftLeases._tiles(e.col, (Span(e.col, lo, hi),)) <= e.tiles.keys():
            raise ValueError('Short draft span has a physical hole')

    def arm_receive(self, req_id, columns):
        """Arm once. Retain native refs until all connector ranks settle."""
        if req_id in self.recv:
            raise RuntimeError('Short receive already in flight')
        entries = []
        for gid, block, span in columns:
            e = self._checked(gid, block, span.col)
            self._require_tiles(e, span.lo, span.hi)
            if (e.pending_receive or e.hi != e.lo or block.block_hash is not None
                    or block.ref_cnt != 1):
                raise ValueError('Short receive needs unshared and uncommitted pages')
            entries.append((e, (span.lo, span.hi)))
        if entries:
            self.pool.touch([e.block for e, _ in entries])
            self.recv[req_id] = (min(e.generation for e, _ in entries), entries)
        for e, interval in entries:
            e.pending_receive = interval

    def settle_receive(self, req_id, generation, *, success):
        ticket = self.recv.get(req_id)
        if ticket is None or ticket[0] != generation:
            raise ValueError('Stale or duplicate short receive completion')
        _, columns = ticket
        for entry, interval in columns:
            if (self.entries.get(entry.block.block_id) is not entry
                    or entry.pending_receive != interval or entry.block.ref_cnt < 1):
                raise RuntimeError('Short receive reference/generation lost')
        del self.recv[req_id]
        for entry, interval in columns:
            if success:
                entry.lo, entry.hi = interval
            else:
                entry.lo = entry.hi = entry.col * PMU
            entry.pending_receive = None
        self.pool.free_blocks([e.block for e, _ in columns])

    def snapshot_io(self, gid, ids, *, receive=False, first_col=0):
        """Serialize under an existing native ref; use exact logical col and ID."""
        snapshots = {}
        for col, bid in enumerate(ids, first_col):
            if bid == 0:
                continue
            e = self.entries.get(bid)
            if e is None:
                continue
            self._checked(gid, e.block, col)
            if (e.pending_receive is not None) != receive:
                continue
            packed = pack_binding(e.snapshot(write=receive))
            if receive:
                # For DMA jobs readable is empty. Do not expose a write-eligible
                # tile outside the validated receive envelope to connectors.
                lo, hi = e.pending_receive
                subs = self._tiles(col, (Span(col, lo, hi),))
                packed[5] = [t if i in subs else [] for i, t in enumerate(packed[5])]
            snapshots[bid] = packed
        return snapshots

    def pin_step(self, seq, blocks):
        if seq in self.steps:
            raise RuntimeError('Duplicate short page GPU step fence')
        refs = tuple(self.entries[bid] for bid in dict.fromkeys(
            b.block_id for b in blocks if not b.is_null
        ))
        for entry in refs:
            self._checked(entry.group, entry.block, entry.col)
        self.pool.touch([entry.block for entry in refs])
        self.steps[seq] = refs

    def finish_step(self, seq):
        refs = self.steps[seq]
        for entry in refs:
            if self.entries.get(entry.block.block_id) is not entry or not entry.block.ref_cnt:
                raise RuntimeError('Short GPU step lost a generation or pin')
        del self.steps[seq]
        self.pool.free_blocks(e.block for e in reversed(refs))

    def receive_generation(self, req_id):
        entries = self.recv.get(req_id)
        return entries[0] if entries else None
