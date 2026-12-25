# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake GET recovery with real load planning and a scripted Store."""

import threading
import time
from unittest.mock import Mock

import pytest

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _DISK_OFFLOAD_BUDGET_FOR_SPLIT,
    _rank_local_db,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
    LoadSpec,
    ReqMeta,
    TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import AttentionSpec


@pytest.fixture
def store():
    sdk = Mock()
    sdk.has_guarded_classic_rdma_store_buffers.return_value = True
    sdk.has_guarded_classic_rdma_store_file_reads.return_value = True
    return sdk


def _receive(store, *, hit=32, local=0, tails=(), hashes=None, rank=0, **options):
    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    coord = worker.MooncakeStoreCoordinator(
        [make_kv_cache_group(["layer0"], spec)],
        scheduler_block_size=16,
        hash_block_size=8,
        enable_partial_hash_hits=True,
    )
    db = _rank_local_db(KeyMetadata("test", 0, 0, 0, (0, 2)), 16, 8)
    thread = worker.KVCacheStoreRecvingThread(
        worker.MooncakeStoreService(store),
        coord,
        [db],
        block_size=16,
        tp_rank=rank,
        ready_event=threading.Event(),
        **options,
    )
    if hashes is None:
        hashes = (hit + 7) // 8
    req = ReqMeta(
        req_id="r",
        token_len_chunk=hit,
        block_ids=(list(range(1, 1 + (hit + 15) // 16)),),
        block_hashes=[BlockHash(bytes([i + 1])) for i in range(hashes)],
        load_spec=LoadSpec(local, hit, True, token_len=hit, tail_key_boundaries=tails),
    )
    thread.add_request(req)
    thread._handle_request(thread.request_queue.get_nowait())
    assert thread.request_queue.unfinished_tasks == 0
    assert thread.get_and_clear_finished_requests() == {"r"}
    return thread


@pytest.mark.parametrize("code", [-200, -800, -707])
def test_retry_uses_only_failed_destinations_after_rotation(store, code):
    get = store.batch_get_into_multi_buffers
    get.side_effect = [[code, 256, code], [256, 256]]
    stats = worker.MooncakeStoreConnectorStats()
    thread = _receive(store, hit=48, rank=1, record_operation=stats.record_operation)
    original, retry = get.call_args_list
    for values, subset in zip(original.args, retry.args, strict=True):
        assert subset == [values[0], values[2]]
    assert thread.get_and_clear_failed_requests() == set()
    assert thread.get_and_clear_block_ids_with_load_errors() == set()
    operation = "load_get_retry" if code == -707 else "load_get_transient_retry"
    assert stats.data["load_get"][0]["num_failed_keys"] == 2
    assert stats.data[operation][0]["num_bytes"] == 512
    assert stats.data[operation][0]["status"] == "ok"


@pytest.mark.parametrize("retry", [[0], [255], [257], [-200], [], OSError()])
def test_incomplete_retry_fails_only_unrecovered_and_unread_blocks(store, retry):
    get = store.batch_get_into_multi_buffers
    get.side_effect = [[256, 256], [256, -200], retry]
    # Rotated batches: [2, 3], [4, 5], [6, 1]. Stop after retrying block 5.
    thread = _receive(
        store,
        hit=96,
        rank=1,
        disk_offload_buffer_budget_bytes=_DISK_OFFLOAD_BUDGET_FOR_SPLIT,
    )
    assert get.call_count == 3
    assert thread.get_and_clear_failed_requests() == {"r"}
    assert thread.get_and_clear_block_ids_with_load_errors() == {5, 6, 1}


@pytest.mark.parametrize(
    "results",
    [
        [-200, -1],
        [0, 255],
        [257, -800],
        [-800] * 9,
        [-901, -707],
        [-901],
        [-900],
        [-801],
        [-706],
        [-704],
        [-10],
    ],
)
def test_permanent_mixed_or_large_failures_do_not_retry(store, results):
    store.batch_get_into_multi_buffers.return_value = results
    thread = _receive(store, hit=len(results) * 16)
    assert store.batch_get_into_multi_buffers.call_count == 1
    assert thread.get_and_clear_failed_requests() == {"r"}
    assert thread.get_and_clear_block_ids_with_load_errors() == set(
        range(1, len(results) + 1)
    )


@pytest.mark.parametrize("code", [-200, -707])
def test_retry_keeps_exact_hits_and_rejects_a_short_read(store, code):
    get = store.batch_get_into_multi_buffers
    get.side_effect = [[code, 256, code], [256, 255]]
    thread = _receive(store, hit=48, rank=1)
    assert get.call_count == 2
    assert thread.get_and_clear_failed_requests() == {"r"}
    assert thread.get_and_clear_block_ids_with_load_errors() == {1}


@pytest.mark.parametrize("buffers,files", [(False, True), (True, False), (True, 1)])
def test_transient_retry_requires_both_explicit_guards(store, buffers, files):
    store.has_guarded_classic_rdma_store_buffers.return_value = buffers
    store.has_guarded_classic_rdma_store_file_reads.return_value = files
    store.batch_get_into_multi_buffers.return_value = [256, -800]
    thread = _receive(store, report_request_only=True)
    assert store.batch_get_into_multi_buffers.call_count == 1
    assert thread.get_and_clear_failed_requests() == {"r"}
    assert thread.get_and_clear_block_ids_with_load_errors() == set()


@pytest.mark.parametrize("code", [-200, -800, -707])
def test_stock_store_only_refreshes_completed_expired_reads(code):
    store = Mock(spec=["batch_get_into_multi_buffers"])
    store.batch_get_into_multi_buffers.side_effect = [[256, code], [256]]
    thread = _receive(store)
    expired = code == -707
    assert store.batch_get_into_multi_buffers.call_count == (2 if expired else 1)
    assert thread.get_and_clear_failed_requests() == (set() if expired else {"r"})
    assert thread.get_and_clear_block_ids_with_load_errors() == (
        set() if expired else {2}
    )


@pytest.mark.parametrize("code,elapsed", [(-800, 2.0), (-707, 10.0)])
def test_slow_read_does_not_retry(store, monkeypatch, code, elapsed):
    now = 0.0

    def get(*args):
        nonlocal now
        now += elapsed
        return [256, code]

    monkeypatch.setattr(time, "perf_counter", lambda: now)
    store.batch_get_into_multi_buffers.side_effect = get
    thread = _receive(store)
    assert store.batch_get_into_multi_buffers.call_count == 1
    assert thread.get_and_clear_block_ids_with_load_errors() == {2}
    assert thread.get_and_clear_failed_requests() == {"r"}


@pytest.mark.parametrize(
    "hit,hashes,boundary",
    [(24, 4, 0), (24, 4, 16), (24, 4, 25), (24, 3, 32), (32, 6, 48), (25, 4, 32)],
)
def test_invalid_hit_never_reads_or_invalidates_local_prefix(
    store, hit, hashes, boundary
):
    thread = _receive(
        store, hit=hit, local=16, hashes=hashes, tails=(TailKeyBoundary(0, boundary),)
    )
    store.batch_get_into_multi_buffers.assert_not_called()
    assert thread.get_and_clear_failed_requests() == {"r"}
    assert thread.get_and_clear_block_ids_with_load_errors() == set()


def test_only_missing_objects_offer_a_shorter_prefix(store):
    store.batch_get_into_multi_buffers.return_value = [-704, 256, 256]
    thread = _receive(store, hit=48, rank=1)
    assert thread.take_missing_offsets(set()) == {}
    assert thread.take_missing_offsets({"r"}) == {"r": 16}
    assert thread.take_missing_offsets({"r"}) == {}
    store.batch_get_into_multi_buffers.return_value = [256, -901, 256]
    assert not _receive(store, hit=48).take_missing_offsets({"r"})


def test_partial_hit_can_use_later_hash_within_same_chunk(store):
    store.batch_get_into_multi_buffers.return_value = [256]
    thread = _receive(
        store, hit=24, local=16, hashes=4, tails=(TailKeyBoundary(0, 32),)
    )
    keys, _, _ = store.batch_get_into_multi_buffers.call_args.args
    assert len(keys) == 1 and keys[0].endswith("@04")
    assert thread.get_and_clear_failed_requests() == set()


@pytest.mark.parametrize("local", [16, 32])
def test_empty_plan_fails_only_when_external_tokens_are_due(store, local):
    thread = _receive(store, local=local, group_participates=[False])
    store.batch_get_into_multi_buffers.assert_not_called()
    assert thread.get_and_clear_failed_requests() == ({"r"} if local < 32 else set())
    assert thread.get_and_clear_block_ids_with_load_errors() == set()
