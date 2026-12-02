# SPDX-License-Identifier: Apache-2.0
"""Logical A019 draft columns to immutable short-page descriptors.

This is a development adapter, not a mounted scheduler/connector patch.
The caller owns leases and verifies generation when taking the snapshot.
"""
from dataclasses import dataclass
from itertools import chain

PMU = 3200
PAGE = 128
HISTORY = 2047
TOKEN_BYTES = 2048
ABI = 'draft-short-page-v2'


def ceildiv(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Tile:
    physical_id: int
    generation: int
    writable: bool


@dataclass(frozen=True)
class Binding:
    """Immutable, leased mapping for one non-null 3200-token block ID.

    tiles entries correspond to absolute columns col*25 ... col*25+24.
    readable is an absolute half-open span of committed source bytes, never
    the query/scratch end; it may be empty for a freshly allocated receive.
    """
    group: int
    logical_id: int
    col: int
    generation: int
    tiles: tuple[Tile | None, ...]
    readable: tuple[int, int]

    def __post_init__(self):
        lo, hi = self.readable
        if not (
            self.group >= 0 and self.logical_id > 0 and self.col >= 0
            and self.generation > 0 and len(self.tiles) == PMU // PAGE
            and self.col * PMU <= lo <= hi <= (self.col + 1) * PMU
        ):
            raise ValueError('Invalid logical draft binding')


@dataclass(frozen=True)
class Part:
    """One compact BLNHC slab for a pure 3- or 2-layer A019 draft group."""
    group: int
    names: tuple[str, ...]
    base_addr: int
    storage_bytes: int
    rows: int

    def __post_init__(self):
        if not (
            self.group >= 0 and len(self.names) in (2, 3)
            and len(set(self.names)) == len(self.names)
            and self.base_addr > 0 and self.base_addr % TOKEN_BYTES == 0
            and self.rows > 1 and self.storage_bytes == self.stride * self.rows
        ):
            raise ValueError('Invalid BLNHC short-page slab')

    @property
    def stride(self):
        return len(self.names) * PAGE * TOKEN_BYTES


def _check(binding, part):
    if binding.group != part.group:
        raise ValueError('Binding and slab group differ')
    seen = set()
    for tile in binding.tiles:
        if tile is None:
            continue
        if (
            not 0 < tile.physical_id < part.rows or tile.generation <= 0
            or tile.physical_id in seen
        ):
            raise ValueError('Null, duplicate, or out-of-range physical draft ID')
        seen.add(tile.physical_id)
    return seen


def _validate_snapshots(tables, part):
    physical, logical, cols = set(), set(), set()
    for b in tables:
        if b is None:
            continue
        ids = _check(b, part)
        if physical & ids or b.logical_id in logical or b.col in cols:
            raise ValueError('Aliased logical or physical draft ID within request')
        physical.update(ids)
        logical.add(b.logical_id)
        cols.add(b.col)


def _segments(binding, part, lo, hi, *, receive=False):
    if not binding.col * PMU <= lo < hi <= (binding.col + 1) * PMU:
        raise ValueError('Segment crosses a logical column or is empty')
    if not receive and not binding.readable[0] <= lo < hi <= binding.readable[1]:
        raise ValueError('Source has no committed coverage for this interval')
    base = binding.col * PMU
    intervals = []
    for t in range(lo // PAGE, ceildiv(hi, PAGE)):
        tile = binding.tiles[t - base // PAGE]
        if tile is None or (receive and not tile.writable):
            raise ValueError('Absent physical tile or non-exclusive destination')
        start = max(lo, t * PAGE) - t * PAGE
        end = min(hi, (t + 1) * PAGE) - t * PAGE
        intervals.append((tile.physical_id, start, end))
    return [
        (part.base_addr + bid * part.stride + (layer * PAGE + lo_) * TOKEN_BYTES,
         (hi_ - lo_) * TOKEN_BYTES)
        for layer in range(len(part.names)) for bid, lo_, hi_ in intervals
    ]


def store_value(binding, part, boundary, *, receive=False):
    """One Store value retains its 3200 key; bytes are layer, then token order."""
    _check(binding, part)
    if boundary <= 0 or boundary != (binding.col + 1) * PMU:
        raise ValueError('Store requires the exact logical checkpoint boundary')
    return _segments(binding, part, boundary - HISTORY, boundary, receive=receive)


def pd_spans(cutoff, sources, destinations, local, remote, *, loaded=()):
    """Exact N-1 path without whole-group fallback or speculative source bytes.

    sources/destinations contain immutable snapshots of advertised columns.
    loaded contains *destination* binding snapshots already certified at this
    same prefix; a null destination is not itself a cache-hit certificate.
    """
    if cutoff <= 0 or (local.group, local.names) != (remote.group, remote.names):
        raise ValueError('Incompatible peer schema or cutoff')
    _validate_snapshots(sources, local)
    _validate_snapshots(chain(destinations, loaded), remote)
    src = {b.col: b for b in sources if b is not None}
    dst = {b.col: b for b in destinations if b is not None}
    have = {b.col: b for b in loaded}
    live_start = max(0, cutoff - HISTORY)
    end_col = ceildiv(cutoff, PMU)
    live_cols = set(range(live_start // PMU, end_col))
    # A019 advertises at most cdiv(W, PMU)+1 columns, including an older
    # optional checkpoint column. Do not extend the old tail ABI implicitly.
    tail_cols = set(range(max(0, end_col - 2), end_col))
    covered_cols = dst.keys() | have.keys()
    if not live_cols <= covered_cols <= tail_cols:
        raise ValueError('Uncertified destination window')
    spans = []
    for col in sorted(covered_cols):
        start = col * PMU
        lo, hi = max(start, live_start), min(start + PMU, cutoff)
        if hi == start + PMU:
            lo = min(lo, hi - HISTORY)  # Next consumer may hit at this boundary.
        if col in have:
            _segments(have[col], remote, lo, hi)
            continue
        if col not in src:
            raise ValueError('Missing required producer draft column')
        a = _segments(src[col], local, lo, hi)
        b = _segments(dst[col], remote, lo, hi, receive=True)
        for (p, n), (d, m) in zip(a, b, strict=True):
            if n != m:
                raise ValueError('Mismatched peer draft segment lengths')
            spans.append((p, d, n))
    return spans


def worker_row(part, logical_ids, bindings, end, start=0):
    """Stage absolute short columns [start,end); absent entries are null 0.

    Return value is a block-table slice, not a position offset. The caller must
    clear earlier columns when a request row is reused and preflight all reads.
    """
    if not 0 <= start <= end <= len(logical_ids) * (PMU // PAGE):
        raise ValueError('Invalid short table slice')
    snapshots = []
    for col, bid in enumerate(logical_ids):
        if not bid:
            continue
        b = bindings.get(bid)
        if b is None:
            raise ValueError('Unmapped non-null logical ID')
        if b.col != col or b.logical_id != bid:
            raise ValueError('Logical table and binding column differ')
        snapshots.append(b)
    _validate_snapshots(snapshots, part)
    result = []
    for col in range(start, end):
        logical_col, sub = divmod(col, PMU // PAGE)
        bid = logical_ids[logical_col]
        tile = bindings[bid].tiles[sub] if bid else None
        result.append(tile.physical_id if tile else 0)
    return result


def pack_binding(binding):
    """Encode as primitive lists for SchedulerOutput and Mooncake msgpack."""
    return [
        binding.group, binding.logical_id, binding.col, binding.generation,
        list(binding.readable),
        [
            [] if t is None else [t.physical_id, t.generation, int(t.writable)]
            for t in binding.tiles
        ],
    ]


def unpack_binding(value):
    """Reject ill-shaped and noninteger metadata before computing addresses."""
    try:
        group, bid, col, gen, readable, tiles = value
        lo, hi = readable
        if any(type(n) is not int for n in (group, bid, col, gen, lo, hi)):
            raise ValueError('Invalid generation or absolute coordinates')
        result = []
        for tile in tiles:
            if tile == []:
                result.append(None)
                continue
            pid, pgen, writable = tile
            if (
                type(pid) is not int or pid <= 0 or type(pgen) is not int
                or pgen <= 0 or type(writable) is not int or writable not in (0, 1)
            ):
                raise ValueError('Invalid short physical tile lease')
            result.append(Tile(pid, pgen, bool(writable)))
        return Binding(group, bid, col, gen, tuple(result), (lo, hi))
    except (TypeError, ValueError) as exc:
        raise ValueError('Malformed short draft binding') from exc
