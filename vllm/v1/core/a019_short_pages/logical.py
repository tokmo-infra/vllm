# SPDX-License-Identifier: Apache-2.0
"""Native BlockPools with disjoint logical IDs and a common reference router."""
from collections import defaultdict

from vllm.v1.core.block_pool import BlockPool


class _Blocks:
    def __init__(self, base, local, resolve=None):
        self.base, self.local, self.resolve = base, local, resolve

    def __getitem__(self, bid):
        if bid == 0:
            return self.local[0]
        if self.base < bid < self.base + len(self.local):
            return self.local[bid - self.base]
        if self.resolve is not None:
            return self.resolve(bid)
        raise IndexError(bid)

    def __len__(self):
        # A019 BlockPool.evict_blocks uses len() as an ID upper bound.
        return self.base + len(self.local)

    def __iter__(self):
        # A019 BlockPool.reset_prefix_cache must only touch its own blocks.
        return iter(self.local)


class _VirtualDraftPool(BlockPool):
    retire_mapping = None

    def get_new_blocks(self, num_blocks):
        # Native reuse watchers run first; their reader may still inspect the
        # old mapping. Retirement must not overwrite the one-slot native hook.
        blocks = super().get_new_blocks(num_blocks)
        if self.retire_mapping is not None:
            for block in blocks:
                self.retire_mapping(block)
        return blocks

    def reset_prefix_cache(self):
        # Native reset is rejected while refs exist, and signals any remaining
        # native watchers before the generation can be discarded.
        if not super().reset_prefix_cache():
            return False
        if self.retire_mapping is not None:
            for block in self.blocks:
                if not block.is_null:
                    self.retire_mapping(block)
        return True

    def evict_blocks(self, block_ids):
        super().evict_blocks(block_ids)
        if self.retire_mapping is not None:
            for bid in block_ids:
                block = self.blocks[bid]
                if block.ref_cnt == 0 and bid not in self._reuse_watchers:
                    self.retire_mapping(block)


class ShortAwareBlockPool(BlockPool):
    def __init__(self, *, short_rows, **kwargs):
        super().__init__(**kwargs)
        self.short_pools = {}
        self.id_ranges = {}
        base = self.num_gpu_blocks - 1
        for gid, rows in sorted(short_rows.items()):
            if type(gid) is not int or type(rows) is not int or rows < 2:
                raise ValueError('Invalid logical short pool specification')
            opts = {**kwargs, 'num_gpu_blocks': rows, 'metrics_collector': None}
            pool = _VirtualDraftPool(**opts)
            for block in pool.blocks[1:]:
                block.block_id += base
            pool.blocks = _Blocks(base, pool.blocks)
            self.short_pools[gid] = pool
            self.id_ranges[gid] = (base + 1, base + rows)
            base += rows - 1
        self.blocks = _Blocks(0, self.blocks, self._get_short_block)

    def _get_short_block(self, bid):
        for gid, (lo, hi) in self.id_ranges.items():
            if lo <= bid < hi:
                return self.short_pools[gid].blocks[bid]
        raise IndexError(bid)

    def touch(self, blocks):
        per_pool = defaultdict(list)
        for b in blocks:
            if not b.is_null:
                per_pool[b.pool].append(b)
        for pool, group in per_pool.items():
            if pool is self:
                super().touch(group)
            else:
                pool.touch(group)

    def evict_blocks(self, block_ids):
        by_pool = defaultdict(set)
        for bid in block_ids:
            by_pool[self.blocks[bid].pool].add(bid)
        for pool, ids in by_pool.items():
            if pool is self:
                super().evict_blocks(ids)
            else:
                pool.evict_blocks(ids)

    def reset_prefix_cache(self):
        # No mutation (including callbacks) unless every pool can reset.
        pools = (self, *self.short_pools.values())
        if any(p.get_num_free_blocks() != p.num_gpu_blocks - 1 for p in pools):
            return False
        if not super().reset_prefix_cache():
            raise RuntimeError('Main pool changed during single-threaded reset')
        for pool in self.short_pools.values():
            if not pool.reset_prefix_cache():
                raise RuntimeError('Short pool changed during single-threaded reset')
        return True

    def take_events(self):
        events = super().take_events()
        for pool in self.short_pools.values():
            events.extend(pool.take_events())
        return events
