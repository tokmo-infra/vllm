"""Run with the release's installed vLLM and actual Store worker/compact layout.

Only the native GET is simulated. A short copy must not be consumed as valid KV.
"""
import ctypes
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker as w
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    ChunkedTokenDatabase, LoadSpec, ReqMeta, TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import CompactGroupStoreLayout, KeyMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import MooncakeStoreService


@pytest.mark.parametrize("boundary", [12, 16])
@pytest.mark.parametrize("reply", ["exact", "zero", "short", "over", "retry_exact", "retry_short"])
def test_nvfp4_scatter_get(boundary, reply):
    meta = KeyMetadata("glm", 0, 0, 0, 0)
    layout = CompactGroupStoreLayout(meta, 16, 4, glm_nvfp4_view_indices=frozenset({0}))
    backing = torch.zeros(3, 16 * 304 + 32, dtype=torch.uint8)
    main = backing[:, 16:-16].view(3, 16, 304)
    draft = torch.zeros(3, 16, 656, dtype=torch.uint8)
    layout.register_kv_caches([main, draft], 3)
    db = ChunkedTokenDatabase(meta, 16, 4, layout)
    hashes = [bytes([i]) for i in range(1, 5)]
    total = boundary * 304 + 16 * 656
    calls = []
    def get(keys, addrs, sizes):
        assert keys == [layout.key_for(0, hashes[boundary // 4 - 1])]
        assert sizes == [[boundary * 304, 16 * 656]]
        calls.append(keys[:])
        if reply.startswith('retry_') and len(calls) == 1:
            return [-707]
        copied = {'zero': 0, 'short': total - 1, 'retry_short': total - 1}.get(reply, total)
        for addr, length in zip(addrs[0], sizes[0], strict=True):
            n = min(copied, length)
            ctypes.memset(addr, 91, n)
            copied -= n
        return [dict(zero=0, short=total-1, retry_short=total-1, over=total+1).get(reply, total)]
    store = Mock(batch_get_into_multi_buffers=get)
    metrics = []
    recv = w.KVCacheStoreRecvingThread(MooncakeStoreService(store),
        SimpleNamespace(load_mask=lambda *_: [[True]]), [db], 16, 0,
        threading.Event(), record_operation=lambda **kw: metrics.append(kw))
    req = ReqMeta('load', boundary - 4, ([2],), hashes,
                  load_spec=LoadSpec(0, boundary-4, True, boundary-4, (TailKeyBoundary(0,boundary),)))
    recv.add_request(req)
    recv._handle_request(recv.request_queue.get_nowait())
    assert recv.request_queue.unfinished_tasks == 0
    assert recv.get_and_clear_finished_requests() == {'load'}
    ok = reply in ('exact', 'retry_exact')
    assert recv.get_and_clear_failed_requests() == (set() if ok else {'load'})
    assert recv.get_and_clear_block_ids_with_load_errors() == (set() if ok else {2})
    assert len(calls) == (2 if reply.startswith('retry_') else 1)
    assert metrics[-1]['status'] == ('ok' if ok else 'partial_failure')
    assert not backing[:, :16].any() and not backing[:, -16:].any()
    if ok:
        assert main[2,:boundary].eq(91).all() and not main[2,boundary:].any()
        assert draft[2].eq(91).all()
