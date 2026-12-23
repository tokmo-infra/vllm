# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated CPU regression against the exact B2 Store worker source."""
from __future__ import annotations

import ast
import logging
import dataclasses
import gc
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import zmq

SOURCE = Path(sys.argv.pop(1))
NULL_BLOCK_ID = 0


def make_socket(ctx, address, socket_type, *, bind):
    sock = ctx.socket(socket_type)
    (sock.bind if bind else sock.connect)(address)
    return sock


NS = dict(
    logger=logging.getLogger(__name__), queue=queue, threading=threading,
    time=time, zmq=zmq, os=os, NULL_BLOCK_ID=NULL_BLOCK_ID,
    make_zmq_socket=make_socket, get_zmq_rpc_path_lookup=lambda config: config.address,
    LOOKUP_MSG=b'L', RESET_MSG=b'R', RESP_ERR=b'err', RESP_OK=b'ok',
    BlobBlockHashes=lambda *_: (), encode_lookup_response=lambda result: result,
    CompactGroupStoreLayout=type('CompactGroupStoreLayout', (), {}),
)
service_path = Path(os.environ.get('GLM_STORE_SERVICE_FILE',
    str(Path(__file__).resolve().parents[5] /
        'vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/store_service.py')))
service_definitions = ast.parse(service_path.read_bytes())
queue_selection = next(node for node in service_definitions.body if isinstance(node, ast.If))
exec(compile(ast.Module(body=[queue_selection], type_ignores=[]), str(service_path), 'exec'), NS)
StoreQueue = NS['StoreQueue']
StoreQueueClosed = NS['StoreQueueClosed']
WANTED = {
    'KVTransferThread': {'run', 'add_request'},
    'KVCacheStoreRecvingThread': {'_handle_request', '_load_request', '_report_load_error'},
    'KVCacheStoreSendingThread': {'add_request'},
    'MooncakeStoreWorker': {'close', 'register_kv_caches'},
    'LookupKeyServer': {'__init__', 'stop'},
    'LookupKeyClient': {'close', 'prefetch', 'discard', 'lookup', '_run_demand_lookup',
                        '_request', '_wait_for_socket'},
}
module = ast.parse(SOURCE.read_bytes())
if any(isinstance(n, ast.Name) and n.id == 'MOONCAKE_NO_AVAILABLE_HANDLE'
       for n in ast.walk(module)):
    NS['MOONCAKE_NO_AVAILABLE_HANDLE'] = ast.literal_eval(next(
        n.value for n in module.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'MOONCAKE_NO_AVAILABLE_HANDLE'
                for t in n.targets)))
if any(isinstance(n, ast.FunctionDef) and n.name == '_retry_transient_reads'
       for n in ast.walk(module)):
    WANTED['KVCacheStoreRecvingThread'].add('_retry_transient_reads')
classes = []
for node in module.body:
    if isinstance(node, ast.ClassDef) and node.name in WANTED:
        nested = [child for child in node.body if isinstance(child, ast.ClassDef)]
        node.body = [method for method in node.body
                     if isinstance(method, ast.FunctionDef)
                     and method.name in WANTED[node.name]]
        assert {method.name for method in node.body} == WANTED[node.name]
        node.body += nested
        classes.append(node)
future = ast.ImportFrom(module='__future__', names=[ast.alias('annotations')], level=0)
guard = next(n for n in module.body if isinstance(n, ast.FunctionDef)
             and n.name == '_require_guarded_store_read')
# The slots dataclass needs a module entry to resolve its annotations.
NS.update(__name__=__name__, dataclasses=dataclasses, Future=Future)
lookup_nodes = [n for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                and n.name in ('LookupState', '_LookupPayload', '_LookupCompletion', '_lookup_signature')]
exec(compile(ast.fix_missing_locations(ast.Module(body=[future, guard, *lookup_nodes, *classes], type_ignores=[])),
             str(SOURCE), 'exec'), NS)
Worker = NS['MooncakeStoreWorker']
Transfer = NS['KVTransferThread']
Recv = NS['KVCacheStoreRecvingThread']
Send = NS['KVCacheStoreSendingThread']
Lookup = NS['LookupKeyServer']
LookupClient = NS['LookupKeyClient']


def testable_multi_connector():
    parent = service_path.parent.parent
    paths = (parent / 'base.py', parent / 'multi_connector.py')
    nodes = []
    for path, name in zip(paths, ('KVConnectorUnsafeInitializationError', 'MultiConnector')):
        node = next(n for n in ast.parse(path.read_bytes()).body
                    if isinstance(n, ast.ClassDef) and n.name == name)
        if name == 'MultiConnector':
            node.body = [n for n in node.body if isinstance(n, ast.AnnAssign) and
                         n.target.id == '_unsafe_initialization' or
                         isinstance(n, ast.FunctionDef) and n.name in (
                             '__init__', 'shutdown', 'get_num_new_matched_tokens',
                             'can_use_direct_local_hits',
                             'update_state_after_alloc', '_aggregate_request_finished')]
        nodes.append(node)
    class Connector:
        def __init__(self, **kwargs):
            pass

    ns = dict(NS, KVConnectorBase_V1=Connector, SupportsHMA=type('SupportsHMA', (), {}))
    exec(compile(ast.Module(body=[future, *nodes], type_ignores=[]), str(paths[1]), 'exec'), ns)
    return ns['MultiConnector'], ns['KVConnectorUnsafeInitializationError']


class LookupRegression(unittest.TestCase):
    def setUp(self):
        self.req = Obj(request_id='r', kv_transfer_params=dict(
            do_remote_prefill=True, transfer_id='x', remote_engine_id='p',
            remote_bootstrap_addr='bootstrap'))
        self.direct = Obj(kv_connector='MooncakeConnector', kv_role='kv_consumer',
                          kv_connector_module_path=None, kv_connector_extra_config={})
        self.store = Obj(kv_connector='MooncakeStoreConnector', kv_role='kv_consumer',
                         kv_connector_module_path=None, kv_connector_extra_config={})

    def pair(self, *children):
        cls, _ = testable_multi_connector()
        workers = [Mock() for _ in children]
        cls._get_connector_classes_and_configs = lambda *_: [
            (Mock(return_value=w), Obj(kv_transfer_config=c))
            for w, c in zip(workers, children)]
        cls.all_children_support_hma = lambda *_: True
        cfg = Obj(kv_transfer_config=self.direct,
                  scheduler_config=Obj(disable_hybrid_kv_cache_manager=False))
        multi = cls(cfg, 'scheduler', None)
        workers[0].get_num_new_matched_tokens.return_value = (1023, True)
        workers[1].get_num_new_matched_tokens.return_value = (None, False)
        return multi, workers

    def test_divergent_hits_require_unambiguous_direct_receiver(self):
        multi, (direct, store) = self.pair(self.direct, self.store)
        direct.supports_divergent_local_hybrid_hits = True
        store.connector_scheduler = Obj(enable_lookup=False)
        self.assertTrue(multi.can_use_direct_local_hits(self.req))
        store.connector_scheduler.enable_lookup = True
        self.assertFalse(multi.can_use_direct_local_hits(self.req))
        store.connector_scheduler.enable_lookup = False
        direct.supports_divergent_local_hybrid_hits = False
        self.assertFalse(multi.can_use_direct_local_hits(self.req))
        direct.supports_divergent_local_hybrid_hits = True
        for key in self.req.kv_transfer_params:
            params = self.req.kv_transfer_params.copy()
            del params[key]
            self.assertFalse(multi.can_use_direct_local_hits(Obj(kv_transfer_params=params)))

    def test_direct_does_not_wait_for_store_but_both_retire(self):
        multi, (direct, store) = self.pair(self.direct, self.store)
        self.assertEqual(multi.get_num_new_matched_tokens(self.req, 0), (1023, True))
        store.get_num_new_matched_tokens.assert_not_called()
        self.assertEqual(multi._requests_to_connector, {'r': 0})
        blocks = object()
        multi.update_state_after_alloc(self.req, blocks, 1023)
        direct.update_state_after_alloc.assert_called_once_with(self.req, blocks, 1023)
        store.update_state_after_alloc.assert_called_once_with(self.req, blocks, 0)
        finish = Mock(return_value=(False, None))
        multi._aggregate_request_finished(self.req, finish)
        self.assertEqual(finish.call_count, 2)
        self.assertFalse(multi._requests_to_connector)

    def test_direct_miss_still_uses_store(self):
        multi, (direct, store) = self.pair(self.direct, self.store)
        direct.get_num_new_matched_tokens.return_value = (0, False)
        store.get_num_new_matched_tokens.side_effect = [(None, False), (128, True)]
        self.assertEqual(multi.get_num_new_matched_tokens(self.req, 0), (None, False))
        self.assertEqual(multi.get_num_new_matched_tokens(self.req, 0), (128, True))
        self.assertEqual(multi._requests_to_connector, {'r': 1})

    def test_other_contracts_still_wait(self):
        d, s = self.direct, self.store

        def changed(cfg, **values):
            return Obj(**(vars(cfg) | values))

        for children in (
            (s, d), (d, s, s),
            (changed(d, kv_role='kv_producer'), s),
            (d, changed(s, kv_role='kv_both')),
            (changed(d, kv_connector_module_path='custom'), s),
            (d, changed(s, kv_connector_module_path='custom')),
            (d, changed(s, kv_connector_extra_config={'save_decode_cache': True})),
            (d, changed(s, kv_connector_extra_config={'lookup_prefetch_limit': 1})),
        ):
            with self.subTest(children=children):
                multi, _ = self.pair(*children)
                result = multi.get_num_new_matched_tokens(self.req, 0)
                self.assertEqual(result, (None, False))

    def test_incomplete_remote_identity_still_waits(self):
        params = self.req.kv_transfer_params
        for key in list(params):
            v = params.pop(key)
            multi, _ = self.pair(self.direct, self.store)
            result = multi.get_num_new_matched_tokens(self.req, 0)
            self.assertEqual(result, (None, False))
            params[key] = v

    def test_late_reply_does_not_poison_next_lookup(self):
        client = LookupClient.__new__(LookupClient)
        with zmq.Context() as ctx, ctx.socket(zmq.REQ) as q, ctx.socket(zmq.REP) as rep:
            for sock in (q, rep):
                sock.linger = 0
                sock.rcvtimeo = sock.sndtimeo = 1000
            q.req_relaxed = q.req_correlate = 1
            rep.bind('inproc://lookup')
            q.connect('inproc://lookup')
            client.socket = q
            with self.assertRaises(TimeoutError):
                client._request((b'A',), time.monotonic() + 0.02)
            self.assertEqual(rep.recv(), b'A')

            # Reply to A only after B is sent. Let libzmq filter A before
            # publishing B, forcing a real POLLIN -> Again transition.
            class Wire:
                stale = False
                poll = q.poll

                def send_multipart(inner, *args, **kwargs):
                    q.send_multipart(*args, **kwargs)
                    rep.send(b'old')
                    self.assertEqual(rep.recv(), b'B')

                def recv(inner, **kwargs):
                    try:
                        return q.recv(**kwargs)
                    except zmq.Again:
                        self.assertFalse(inner.stale)
                        inner.stale = True
                        rep.send(b'new')
                        raise

            client.socket = Wire()
            self.assertEqual(client._request((b'B',), time.monotonic() + 1), b'new')
            self.assertTrue(client.socket.stale)
            self.assertFalse(rep.poll(0))

    def test_no_resend_or_deadline_extension(self):
        client = LookupClient.__new__(LookupClient)
        client.socket = Mock()
        client.socket.recv.side_effect = zmq.Again()
        client._wait_for_socket = Mock(side_effect=[None, None, TimeoutError()])
        deadline = time.monotonic() + 1
        with self.assertRaises(TimeoutError):
            client._request((b'reset',), deadline)
        self.assertEqual([c.args for c in client._wait_for_socket.call_args_list], [
            (zmq.POLLOUT, deadline), (zmq.POLLIN, deadline), (zmq.POLLIN, deadline)])
        client.socket.send_multipart.assert_called_once()

    def test_send_failure_is_not_retried(self):
        client = LookupClient.__new__(LookupClient)
        client.socket = Mock()
        client.socket.send_multipart.side_effect = zmq.Again()
        with self.assertRaises(zmq.Again):
            client._request((b'B',), time.monotonic() + 1)
        client.socket.send_multipart.assert_called_once()
        client.socket.recv.assert_not_called()


class StoreLifecycleTest(unittest.TestCase):
    def test_guard_requires_initialized_classic_store(self):
        require = NS['_require_guarded_store_read']
        for flag in (None, False, 1):
            store = Obj(has_guarded_classic_rdma_store_file_reads=lambda: True)
            if flag is not None:
                store.has_guarded_classic_rdma_store_buffers = lambda: flag
            with self.assertRaisesRegex(RuntimeError, 'initialized guarded'):
                require(store, Obj(protocol='rdma', enable_offload=True))
        store = Obj(has_guarded_classic_rdma_store_buffers=lambda: True)
        with self.assertRaisesRegex(RuntimeError, 'initialized guarded'):
            require(store, Obj(protocol='tcp', enable_offload=False))
        require(store, Obj(protocol='rdma', enable_offload=False))

    def test_offload_requires_specific_native_file_capability(self):
        require = NS['_require_guarded_store_read']
        store = Obj(has_guarded_classic_rdma_store_buffers=lambda: True)
        for f in (None, True, lambda: False, lambda: 1):
            store.has_guarded_classic_rdma_store_file_reads = f
            with self.assertRaisesRegex(RuntimeError, 'guarded file reads'):
                require(store, Obj(protocol='rdma', enable_offload=True))
        store.has_guarded_classic_rdma_store_file_reads = lambda: True
        require(store, Obj(protocol='rdma', enable_offload=True))

    def test_idle_thread_does_not_retain_previous_request(self):
        class Payload:
            pass

        first_done = threading.Event()
        second_get = threading.Event()

        class InstrumentedQueue(StoreQueue):
            def get(self, *args, **kwargs):
                if first_done.is_set():
                    second_get.set()
                return super().get(*args, **kwargs)

        q = InstrumentedQueue()
        payload = Payload()
        ref = weakref.ref(payload)
        q.put(payload)
        del payload

        def handle(_):
            q.task_done()
            first_done.set()

        thread = self.start_transfer(q, handle)
        try:
            self.assertTrue(second_get.wait(timeout=2))
            self.assertTrue(thread.is_alive())
            self.assertIsNone(ref())
        finally:
            q.shutdown()
            thread.join(timeout=2)

    def test_finished_lookup_rpc_retires_without_cyclic_gc(self):
        # A callback registered before completion stays on CPython Future.
        # A bound state method would keep future->state->future (and its
        # result) alive until a later cyclic GC, even after discard.
        class Result:
            pass
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            for cancel in (False, True):
                future = Future()
                state = NS['LookupState'](future, (1, 1, b'x'), deadline=10)
                self.assertIsNone(state.completed_at)
                future_ref = weakref.ref(future)
                start = time.monotonic()
                if cancel:
                    self.assertTrue(state.cancel_queued())
                else:
                    value = Result()
                    value_ref = weakref.ref(value)
                    future.set_result(value)
                    del value
                self.assertGreaterEqual(state.completed_at, start)
                self.assertLessEqual(state.completed_at, time.monotonic())
                del state, future
                self.assertIsNone(future_ref())
                if not cancel:
                    self.assertIsNone(value_ref())
        finally:
            if gc_was_enabled:
                gc.enable()
            gc.collect()

    def test_local_only_empty_plan_success(self):
        self.empty(has_external=False, intermediate=False, hma=False, fails=False)

    def test_missing_external_data_fail_both_layouts(self):
        for hma in (False, True):
            with self.subTest(hma=hma):
                self.empty(has_external=True, intermediate=False, hma=hma, fails=True)

    def test_intermediate_still_fails(self):
        self.empty(has_external=True, intermediate=True, hma=True, fails=True)

    def test_plan_error_does_not_evict_shared_prefix(self):
        for hma in (False, True):
            self.empty(has_external=True, intermediate=False, hma=hma, fails=True,
                       invalid_plan=True)

    def test_async_single_group_failure_reports_request_only(self):
        thread = Recv.__new__(Recv)
        thread._is_hma_required = False
        thread._report_request_only = True
        failed = []
        thread.set_failed_request = failed.append
        thread._add_load_error_block_ids = lambda _: self.fail('published block IDs')
        thread._report_load_error('async-read', [12])
        self.assertEqual(failed, ['async-read'])

    def test_small_plain_layout_rejects_negative_tail_index_before_get(self):
        for boundary in (0, 32, 128, 192):
            with self.subTest(boundary=boundary):
                thread = Recv.__new__(Recv)
                thread.block_size = 64
                thread.coord = Obj(load_mask=lambda *_,request_end: [[True]])
                thread.group_participates = [True]
                thread.token_databases = [Obj(
                    store_layout=Obj(block_size=64), hash_block_size=64,
                    process_tokens=lambda *_: [(0, 64, b'good')],
                )]
                failed = []
                thread.set_failed_request = failed.append
                thread._load_request(Obj(req_id='bad-tail', block_hashes=[b'good', b'other'],
                    load_spec=Obj(token_len=64, vllm_cached_tokens=0,
                                  request_end=None, intermediate_checkpoint=False,
                                  tail_key_boundaries=[Obj(group_id=0, num_tokens=boundary)])))
                self.assertEqual(failed, ['bad-tail'])

    def test_split_reads_preserve_rotated_failure_suffix(self):
        # Run the real load method + splitter. Rank 1 rotates [1..6] to
        # [2,3 | 4,5 | 6,1]. A completed first batch must never be discarded.
        names = {'_sum_batch_bytes', '_rotate_list', '_split_disk_offload_load_batches',
                 '_estimate_disk_offload_staging_bytes', '_align_up'}
        body = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in names]
        self.assertEqual({n.name for n in body}, names)
        deps = dict(NS, _DIRECT_IO_ALIGNMENT=4096, _DIRECT_IO_PADDING_BYTES=8192,
                    envs=Obj(VLLM_MOONCAKE_STORE_TIER_LOG=False), LEASE_EXPIRED=-707)
        exec(compile(ast.Module(body=[future, *body], type_ignores=[]), str(SOURCE), 'exec'), deps)
        st = Obj(block_size=64, local_shard_ids=[0], key_for=lambda _, h: h,
                 prepare_values=lambda *_: ([[i] for i in range(6)], [[64]] * 6, list(range(1, 7))))
        req = Obj(req_id='split', block_ids=[list(range(1, 7))], block_hashes=list('abcdef'),
                  load_spec=Obj(token_len=384, vllm_cached_tokens=0, tail_key_boundaries=[],
                                request_end=None, intermediate_checkpoint=False))
        for outcome, expected, ncall in [('ok', [], 3), ('partial', [[5, 6, 1]], 2),
                                          ('exception', [[4, 5, 6, 1]], 2),
                                          ('short', [[5, 6, 1]], 2), ('zero', [[5, 6, 1]], 2),
                                          ('retry_short', [[5, 6, 1]], 2)]:
            with self.subTest(outcome=outcome), patch.dict(NS, {n:deps[n] for n in names | {'envs', 'LEASE_EXPIRED'}}):
                t=Recv.__new__(Recv); t.tp_rank=1; t.block_size=64
                t.coord=Obj(load_mask=lambda *_,request_end:[[True]*6]); t.group_participates=[True]
                t.usable_disk_offload_buffer_budget_bytes=t.disk_offload_buffer_budget_bytes=24576
                t.token_databases=[Obj(store_layout=st, process_tokens=lambda *_:[
                    (64*i, 64*(i+1), h) for i,h in enumerate(req.block_hashes)])]
                calls=[]; bad=[]
                def get(keys, *_):
                    calls.append(list(keys))
                    if len(calls)==2 and outcome=='exception': raise OSError('test read')
                    return [64, {'partial':-1,'short':63,'zero':0,'retry_short':-707}.get(outcome,64)] if len(calls)==2 else [64,64]
                t._report_load_error=lambda _, blocks:bad.append(blocks)
                recorded=[]
                t._record_operation=lambda op,*a,**k:recorded.append((op,k['status'],k['num_failed_keys']))
                t.store_service=Obj(get=get); t.store=Obj()
                def retry(store,keys,addrs,sizes,res):
                    self.assertEqual(outcome,'retry_short'); self.assertEqual(res,[64,-707]);return [64,63]
                with patch.dict(NS,{'retry_expired_get_once':retry}):
                    t._load_request(req)
                if outcome=='retry_short':self.assertIn(('load_get_retry','partial_failure',1),recorded)
                self.assertEqual(calls, [['b','c'],['d','e'],['f','a']][:ncall]); self.assertEqual(bad,expected)

    def test_queue_drains_before_nowait_is_closed(self):
        q = StoreQueue()
        with self.assertRaises(queue.Empty):
            q.get_nowait()
        q.put(1)
        q.shutdown()
        self.assertEqual(q.get_nowait(), 1)
        q.task_done()
        with self.assertRaises(StoreQueueClosed):
            q.get_nowait()

    def empty(self, *, has_external, intermediate, hma, fails, invalid_plan=False):
        req = Obj(req_id='case', block_ids=([19, 4],), block_hashes=[], load_spec=Obj(
            token_len=128, request_end=192, intermediate_checkpoint=intermediate,
            vllm_cached_tokens=0 if has_external else 128, tail_key_boundaries=(),
        ))
        thread = Recv.__new__(Recv)
        thread.request_queue = StoreQueue()
        thread.block_size = 64
        thread.token_databases = []
        thread._is_hma_required = hma
        thread._report_request_only = True
        thread._validate_intermediate_load = lambda *_: False
        done, failed, invalid = [], [], []
        thread.set_finished_request = done.append
        thread.set_failed_request = failed.append
        thread._add_load_error_block_ids = invalid.extend

        def load_mask(*_, request_end):
            self.assertEqual(request_end, None if intermediate else 192)
            if invalid_plan:
                raise ValueError('synthetic planning error')
            return ()

        thread.coord = Obj(load_mask=load_mask)
        thread.request_queue.put(req)
        thread._handle_request(thread.request_queue.get())
        self.assertEqual(thread.request_queue.unfinished_tasks, 0)
        self.assertEqual(done, ['case'])
        self.assertEqual(failed, ['case'] if fails else [])
        self.assertEqual(invalid, [])  # No GET touched the shared prefix.

    @staticmethod
    def worker():
        result = Worker()
        result._close_lock = threading.Lock()
        result.closed = []
        def close():
            result.closed.append(True)
            return 0

        result.store = Obj(close=close)
        result.store_service = Obj(load_queue=StoreQueue(), save_queue=StoreQueue())
        result.kv_recv_threads = []
        result.kv_send_thread = result.lookup_server = None
        return result

    @staticmethod
    def start_transfer(q, callback):
        thread = Transfer()
        thread.request_queue = q
        thread.ready_event = threading.Event()
        thread._handle_request = callback
        thread.start()
        assert thread.ready_event.wait(timeout=2)
        return thread

    def test_drains_shared_queue_and_joins_all_threads(self):
        w = self.worker()
        q = w.store_service.load_queue
        done = []

        def handle(value):
            self.assertEqual(w.closed, [])
            done.append(value)
            q.task_done()

        w.kv_recv_threads = [self.start_transfer(q, handle) for _ in range(3)]
        refs = list(w.kv_recv_threads)
        for value in range(30):
            q.put(value)
        w.close()
        w.close()
        self.assertCountEqual(done, range(30))
        self.assertTrue(all(not thread.is_alive() for thread in refs))
        self.assertEqual(w.closed, [True])
        self.assertEqual(q.unfinished_tasks, 0)
        with self.assertRaises(StoreQueueClosed):
            q.put(50)

    def test_slow_native_write_drains_in_one_shutdown(self):
        w = self.worker()
        entered, release, waiting = (threading.Event() for _ in range(3))
        q = w.store_service.save_queue

        def handle(_):
            entered.set()
            assert release.wait(timeout=4)
            q.task_done()

        w.kv_send_thread = self.start_transfer(q, handle)
        q.put('native-write')
        self.assertTrue(entered.wait(timeout=2))
        clock = iter((1.0, 7.0))
        before_join = w.kv_send_thread.join

        def join(timeout=None):
            if timeout is None:
                waiting.set()
            before_join(timeout=timeout)

        w.kv_send_thread.join = join
        with ThreadPoolExecutor() as executor, patch.dict(
            NS, {'time': Obj(monotonic=lambda: next(clock))}
        ):
            closed = executor.submit(w.close)
            concurrent_close = executor.submit(w.close)
            try:
                self.assertTrue(waiting.wait(timeout=2))
                self.assertEqual(w.closed, [])
                self.assertIsNotNone(w.store)
                self.assertFalse(closed.done())
                self.assertFalse(concurrent_close.done())
                with self.assertRaises(StoreQueueClosed):
                    q.put('late')
            finally:
                release.set()
            closed.result(timeout=2)
            concurrent_close.result(timeout=2)
        self.assertEqual(w.closed, [True])

    def test_registration_failure_cannot_reenter_when_cleanup_failed(self):
        w = self.worker()
        w._capacity_only = False
        attempts = []

        def register(caches):
            attempts.append(caches)
            raise ValueError('second native registration failed')

        w._register_kv_caches = register
        w.store.close = lambda: -1
        with self.assertRaisesRegex(ValueError, 'second native registration'):
            w.register_kv_caches({'first': 1, 'second': 2})
        with self.assertRaisesRegex(RuntimeError, 'cannot be registered twice'):
            w.register_kv_caches({'other': 3})
        self.assertEqual(attempts, [{'first': 1, 'second': 2}])

    def test_native_close_error_cannot_be_relabelled_success(self):
        w = self.worker()
        statuses = iter((-2, 0))
        w.store.close = lambda: next(statuses)
        with self.assertRaisesRegex(RuntimeError, 'close failed: -2'):
            w.close()
        with self.assertRaisesRegex(RuntimeError, 'teardown was not confirmed'):
            w.close()
        self.assertEqual(next(statuses), 0)

    def test_failed_borrower_cleanup_retains_owner_and_refuses_new_start(self):
        multi, unsafe = testable_multi_connector()
        closed = []
        owner = Obj(shutdown=lambda: closed.append('owner'))
        borrower = self.worker()
        cfg = Obj(kv_transfer_config=Obj(kv_connector='MooncakeConnector',
                                         kv_connector_extra_config={}),
                  scheduler_config=Obj(disable_hybrid_kv_cache_manager=False))

        def broken_borrower(*args):
            raise unsafe(borrower)

        multi._get_connector_classes_and_configs = lambda *_: (
            (lambda *_: owner, cfg), (broken_borrower, cfg))
        multi.all_children_support_hma = lambda *_: True
        with self.assertRaises(unsafe):
            multi(cfg, 'worker', None)
        held, resource = multi._unsafe_initialization
        self.assertIs(held._connectors[0], owner)
        self.assertIs(resource, borrower)
        with self.assertRaisesRegex(RuntimeError, 'recycle the worker'):
            held.shutdown()
        with self.assertRaisesRegex(RuntimeError, 'recycle the worker'):
            multi(cfg, 'worker', None)
        self.assertEqual(closed, [])

    def test_borrower_closes_before_owner_and_blocks_owner_on_failure(self):
        multi, _ = testable_multi_connector()
        events = []
        connector = multi.__new__(multi)

        def close_borrower():
            events.append('borrower')
            if len(events) == 1:
                raise RuntimeError('not drained')

        connector._connectors = [Obj(shutdown=lambda: events.append('owner')),
                                 Obj(shutdown=close_borrower)]
        connector._ktc_kv_transfer_config = [
            Obj(kv_connector='MooncakeConnector', kv_connector_extra_config={}),
            Obj(kv_connector='MooncakeStoreConnector',
                kv_connector_extra_config={'reuse_pd_transfer_engine': True}),
        ]
        with self.assertRaisesRegex(RuntimeError, 'not drained'):
            connector.shutdown()
        self.assertEqual(events, ['borrower'])
        connector.shutdown()
        self.assertEqual(events, ['borrower', 'borrower', 'owner'])

    def test_failed_bind_closes_context(self):
        ctx = zmq.Context()
        with patch.dict(NS, {'zmq': Obj(Context=lambda: ctx, REP=zmq.REP)}):
            with self.assertRaises(zmq.ZMQError):
                Lookup(self.worker(), Obj(address='ipc:///missing-dir-oom-probe/socket'))
        self.assertTrue(ctx.closed)

    def test_client_keeps_socket_open_until_active_rpc_drains(self):
        client = LookupClient.__new__(LookupClient)
        client.ctx = zmq.Context()
        client.socket = client.ctx.socket(zmq.REQ)
        client._close_lock = threading.Lock()
        client.executor = ThreadPoolExecutor(max_workers=1)
        entered, release, closing = (threading.Event() for _ in range(3))
        before_shutdown = client.executor.shutdown

        def shutdown(**kwargs):
            closing.set()
            before_shutdown(**kwargs)

        def active():
            entered.set()
            assert release.wait(timeout=4)
            assert not client.socket.closed

        client.executor.shutdown = shutdown
        first = client.executor.submit(active)
        self.assertTrue(entered.wait(timeout=2))
        pending = client.executor.submit(lambda: self.fail('queued RPC must cancel'))
        client._lookups = {'first': first, 'pending': pending}
        with ThreadPoolExecutor() as executor:
            done = executor.submit(client.close)
            try:
                self.assertTrue(closing.wait(timeout=2))
                self.assertFalse(client.socket.closed)
            finally:
                release.set()
            done.result(timeout=2)
        first.result(timeout=2)
        self.assertTrue(pending.cancelled())
        self.assertEqual(client._lookups, {})
        self.assertTrue(client.socket.closed and client.ctx.closed)
        client.close()

    def test_cancelled_prefetch_reserves_queue_slot_until_dequeued(self):
        client = LookupClient.__new__(LookupClient)
        client._lookups = {}
        client._prefetch_slots = threading.BoundedSemaphore(1)
        client._lookup_timeout_s = 10
        client.circuit_breaker = Obj(allow=lambda: True)
        calls = []
        client._lookup = lambda tokens, hashes, _: calls.append((tokens, hashes))
        release = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as ex:
            client.executor = ex
            ex.submit(release.wait, 4)
            try:
                self.assertTrue(client.prefetch('initial', 1, [b'x']))
                cancelled = client._lookups['initial'].future
                client.discard('initial')
                self.assertTrue(cancelled.cancelled())
                for i in range(100):
                    self.assertFalse(client.prefetch(str(i), 1, [b'other']))
                self.assertEqual(client._lookups, {})
            finally:
                release.set()
            ex.submit(lambda: None).result(timeout=2)
            self.assertEqual(calls, [])
            self.assertTrue(client.prefetch('new', 2, [b'y']))
            client._lookups['new'].future.result(timeout=2)
        self.assertEqual(calls, [(2, [b'y'])])

    def lookup_client(self, executor, timeout=10):
        client = LookupClient.__new__(LookupClient)
        client.executor = executor
        client._lookups = {}
        client._prefetch_slots = threading.BoundedSemaphore(1)
        client._lookup_timeout_s = timeout
        client._lookup_ttl_s = 2
        client.breaker_events = []
        client.circuit_breaker = Obj(
            allow=lambda: True,
            record_failure=lambda: client.breaker_events.append('failure'),
            record_success=lambda: client.breaker_events.append('success'),
        )
        return client

    def test_demand_expiry_and_discard_release_queued_hashes_before_dequeue(self):
        class Hash:
            pass

        entered, release = threading.Event(), threading.Event()

        def hold():
            entered.set()
            assert release.wait(4)

        with ThreadPoolExecutor(max_workers=1) as executor:
            blocker = executor.submit(hold)
            try:
                self.assertTrue(entered.wait(2))
                client = self.lookup_client(executor)
                client._lookup = lambda *_: self.fail('cancelled RPC was issued')
                with patch.dict(NS, {'MooncakeLookupResult': int}):
                    refs = []
                    for index in range(32):
                        item = Hash()
                        refs.append(weakref.ref(item))
                        if index % 2:
                            client._lookup_timeout_s = 10
                            self.assertIsNone(client.lookup(str(index), 2, [item, b'end'], True))
                            client.discard(str(index))
                        else:
                            client._lookup_timeout_s = 1e-100
                            self.assertEqual(client.lookup(str(index), 2, [item, b'end']), 0)
                        del item
                self.assertFalse(blocker.done())
                self.assertEqual(client._lookups, {})
                self.assertEqual(client.breaker_events, [])
                self.assertTrue(all(ref() is None for ref in refs))
            finally:
                release.set()
            blocker.result(timeout=2)

    def test_running_demand_takes_hash_ownership_before_discard(self):
        class Hash:
            pass

        entered, release = threading.Event(), threading.Event()
        item = Hash()
        ref = weakref.ref(item)

        def rpc(tokens, hashes, deadline):
            entered.set()
            assert release.wait(4)
            return len(hashes) if hashes[0] is ref() and ref() is not None else -1

        with ThreadPoolExecutor(max_workers=1) as executor:
            client = self.lookup_client(executor)
            client._lookup = rpc
            try:
                self.assertIsNone(client.lookup('active', 2, [item, b'end'], True))
                state = client._lookups['active']
                del item
                self.assertTrue(entered.wait(2))
                client.discard('active')
                self.assertFalse(state.future.cancelled())
                self.assertIsNotNone(ref())
            finally:
                release.set()
            self.assertEqual(state.future.result(timeout=2), 2)
            executor.submit(lambda: None).result(timeout=2)
            self.assertIsNone(ref())

    def test_failed_prefetch_does_not_pin_hashes_or_exception_chains(self):
        class Hash:
            pass

        with ThreadPoolExecutor(max_workers=1) as executor:
            client = self.lookup_client(executor)
            refs = []
            for i in range(32):
                kind = client._LookupExpired if i % 2 else RuntimeError

                def fail(*args):
                    try:
                        raise ValueError('inner')
                    except ValueError as inner:
                        raise kind('outer') from inner

                client._lookup = fail
                item = Hash()
                refs.append(weakref.ref(item))
                self.assertTrue(client.prefetch(str(i), 2, [item, b'end']))
                del item
                executor.submit(lambda: None).result(timeout=2)
                error = client._lookups[str(i)].future.exception(timeout=2)
                self.assertIs(type(error), kind)
                self.assertEqual(str(error), 'outer')
                self.assertIsNone(error.__traceback__)
                self.assertIsNone(error.__context__)
                self.assertIsNone(error.__cause__)
            gc.collect()
            self.assertEqual(len(client._lookups), 32)
            self.assertTrue(all(ref() is None for ref in refs))
            with patch.dict(NS, {'MooncakeLookupResult': int}):
                for req_id in ('0', '1'):
                    consumer_hash = Hash()
                    consumer_ref = weakref.ref(consumer_hash)
                    self.assertEqual(client.lookup(
                        req_id, 2, [consumer_hash, b'end'], non_block=True), 0)
                    del consumer_hash
                    gc.collect()
                    self.assertIsNone(consumer_ref())
                    self.assertIn(req_id, client._lookups)
                    self.assertEqual(client.lookup(
                        req_id, 2, [b'new', b'end'], non_block=True), 0)
                self.assertEqual(client.breaker_events, ['failure'])

    def test_repeated_cycles_do_not_leave_lookup_threads(self):
        fd_path = '/proc/self/fd' if os.path.isdir('/proc/self/fd') else '/dev/fd'
        before_fds = len(os.listdir(fd_path))
        before = {id(th) for th in threading.enumerate()}
        with tempfile.TemporaryDirectory(prefix='mc-') as directory:
            for _ in range(4):
                w = self.worker()
                w.lookup_server = Lookup(w, Obj(address=f'ipc://{directory}/z'))
                w.close()
                self.assertEqual(w.closed, [True])
        self.assertEqual({id(th) for th in threading.enumerate()}, before)
        if fd_path == '/proc/self/fd':
            self.assertEqual(len(os.listdir(fd_path)), before_fds)

    def test_late_save_does_not_leave_ledger(self):
        thread = Send.__new__(Send)
        thread.done_task_lock = threading.Lock()
        thread.stored_requests = {'r': {4}}
        thread.request_queue = StoreQueue()
        thread.request_queue.shutdown()
        with self.assertRaises(StoreQueueClosed):
            thread.add_request(Obj(req_id='r', store_job_id=5))
        self.assertEqual(thread.stored_requests, {'r': {4}})

    def test_lookup_server_idle_drops_previous_frames_and_response(self):
        class Payload:
            pass

        class Frame:
            def __init__(self, payload):
                self.buffer = payload

        blocked = threading.Event()
        unblock = threading.Event()
        refs = []

        def receive(*, copy):
            self.assertFalse(copy)
            if not refs:
                blob = Payload()
                frame = Frame(blob)
                refs.extend((weakref.ref(blob), weakref.ref(frame)))
                return [b'L', b'\x40', b'\x10', frame]
            blocked.set()
            unblock.wait(timeout=3)
            raise zmq.Again()

        def lookup(_tokens, blob):
            self.assertIs(refs[0](), blob)
            result = Payload()
            refs.append(weakref.ref(result))
            return result

        w = self.worker()
        w.lookup = lookup
        socket = Obj(recv_multipart=receive, setsockopt=lambda *_: None,
                     send=lambda _: None, close=lambda **_: None)
        with patch.dict(NS, {'make_zmq_socket': lambda *a, **k: socket,
                            'BlobBlockHashes': lambda blob, _: blob}):
            server = Lookup(w, Obj(address='ipc:///unused-lookup-lifetime'))
            try:
                self.assertTrue(blocked.wait(timeout=2))
                self.assertEqual(len(refs), 3)
                self.assertEqual([ref() is None for ref in refs], [True] * 3)
            finally:
                server.stop()
                unblock.set()
                server.thread.join(timeout=2)
                self.assertFalse(server.thread.is_alive())

    def test_real_zmq_lookup_drains_before_store_close(self):
        w = self.worker()
        entered, release = threading.Event(), threading.Event()
        joining = threading.Event()

        def lookup(*_):
            entered.set()
            release.wait(timeout=3)
            self.assertEqual(w.closed, [])
            return b'hit'

        w.lookup = lookup
        with tempfile.TemporaryDirectory(prefix='mc-') as directory:
            address = f'ipc://{directory}/z'
            server = w.lookup_server = Lookup(w, Obj(address=address))
            join = server.thread.join

            def observe_join(*args, **kwargs):
                joining.set()
                return join(*args, **kwargs)

            server.thread.join = observe_join
            ctx = zmq.Context()
            client = make_socket(ctx, address, zmq.REQ, bind=False)
            client.setsockopt(zmq.RCVTIMEO, 2000)
            closer = ThreadPoolExecutor(max_workers=1)
            try:
                client.send_multipart([b'L', b'\x40', b'\x00', b''])
                self.assertTrue(entered.wait(timeout=2))
                closed = closer.submit(w.close)
                self.assertTrue(joining.wait(timeout=2))
                self.assertEqual(w.closed, [])
                self.assertFalse(closed.done())
                release.set()
                closed.result(timeout=2)
                self.assertEqual(client.recv(), b'hit')
                self.assertFalse(server.thread.is_alive())
                self.assertTrue(server.socket.closed and server.ctx.closed)
                self.assertEqual(w.closed, [True])
            finally:
                release.set()
                closer.shutdown()
                w.close()
                client.close(linger=0)
                ctx.term()


if __name__ == '__main__':
    unittest.main(verbosity=2)
