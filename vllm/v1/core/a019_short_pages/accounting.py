"""Low-frequency scheduler-side occupancy sample; no device synchronization."""
import json
import time
from vllm.logger import init_logger

log = init_logger(__name__)


def sample(scheduler, clock=time.monotonic):
    if clock() < getattr(scheduler, '_short_next_sample', 0.):
        return
    scheduler._short_next_sample = clock() + 0.8
    cfg = scheduler.kv_cache_config
    pool = scheduler.kv_cache_manager.block_pool
    leases = scheduler.kv_cache_manager.draft_short.leases
    rows = cfg.draft_short_rows
    groups = {g: [0, 0] for g in rows}  # active (including pins), recyclable
    for entry in leases.entries.values():
        groups[entry.group][int(entry.block.ref_cnt == 0)] += len(entry.tiles)
    for gid, (active, idle) in groups.items():
        if active + idle + len(leases.free[gid]) != rows[gid] - 1:
            raise ValueError('Short allocator accounting lost or duplicated tiles')
    log.info('QWEN38_SHORT_OCC %s', json.dumps(dict(unix=time.time(),
             rank=scheduler.vllm_config.parallel_config.data_parallel_rank,
             main=pool.num_gpu_blocks - 1 - pool.get_num_free_blocks(),
             main_cap=pool.num_gpu_blocks, draft=groups, draft_cap=rows)))
