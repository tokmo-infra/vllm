"""Single-writer shadow for the native draft BlockTables; owns no GPU KV."""
from .binding import PAGE, PMU, ceildiv, _validate_snapshots


class ShortTableWriter:
    """Use from creation of zero-initialized tables; retain shadows across row reuse.

    Only this writer can stage these draft rows. Call once per (request index,
    group) in each native write flush. Keep scheduler/connector leases separate.
    """
    def __init__(self, tables):
        self.tables = tables
        self.rows = {}

    def stage(self, index, groups, history, writes):
        h0, h1 = history
        w0, w1 = writes
        tb = self.tables
        if not (0 <= h0 <= h1 == w0 <= w1 and 0 <= index < tb.max_num_reqs and tb.cp_size == 1):
            raise ValueError('unsupported position or CP')
        first, end = h0 // PAGE, ceildiv(w1, PAGE)
        pending = {}
        for gid, part, logical_ids, bindings in groups:
            if gid in pending or not 0 <= gid < len(tb.block_tables) or tb.block_sizes[gid] != PAGE:
                raise ValueError('invalid group')
            width = tb.block_tables[gid].gpu.shape[1]
            if end > width or end > len(logical_ids)*(PMU//PAGE):
                raise ValueError('short page outside table')
            live = {}
            snaps = {}
            for c in range(first, end):
                logical_col, sub = divmod(c, PMU//PAGE)
                bid = logical_ids[logical_col]
                b = bindings.get(bid)
                if b is None or b.logical_id != bid or b.col != logical_col:
                    raise ValueError('invalid logical binding')
                snaps[logical_col] = b
                tile = b.tiles[sub]
                if tile is None: raise ValueError('missing draft tile')
                pos = c*PAGE
                lo,hi=max(pos,h0),min(pos+PAGE,h1)
                if lo<hi and not b.readable[0]<=lo<hi<=b.readable[1]:
                    raise ValueError('draft history is not committed')
                if max(w0,pos)<min(w1,pos+PAGE) and not tile.writable:
                    raise ValueError('CoW required')
                live[c]=tile.physical_id
            _validate_snapshots(snaps.values(),part)
            old = self.rows.get((gid,index), {})
            dirty = [c for c in old.keys()|live.keys() if old.get(c,0) != live.get(c,0)]
            # Native staging has bounded write descriptors per request/group.
            # A far jump therefore uses a single wide write once, never two
            # overlapping writes and never a synchronizing CPU readback.
            if dirty:
                lo,hi=min(dirty),max(dirty)+1
                patch=(lo,[live.get(c,0) for c in range(lo,hi)])
            else: patch=None
            pending[gid]=(width,live,patch)
        words=0
        for gid,(width,live,patch) in pending.items():
            if patch:
                offset, values=patch
                tb.block_tables[gid].stage_write(index,offset,values);words+=len(values)
            tb.num_blocks.np[gid,index]=width  # leave the native gather contract identical
            self.rows[gid,index]=live
        return words
