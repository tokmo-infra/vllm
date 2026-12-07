# SPDX-License-Identifier: Apache-2.0
"""CPU replay of the archived production methods; no vLLM or GPU import."""
from __future__ import annotations

import ast
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

ROOT = Path(__file__).resolve().parent


class Meta:
    def __init__(self, *_):
        self.requests = []

    def add_request(self, req):
        self.requests.append(req)


class Store:
    def __init__(self):
        self.lookups = []
        self.prefetches = []

    def lookup(self, req_id, *_, **__):
        self.lookups.append(req_id)
        return Obj(hit_length=4096, intermediate_checkpoint=False, tail_key_boundaries=[])

    def prefetch(self, req_id, *_):
        self.prefetches.append(req_id)

    def discard(self, _):
        pass


def scheduler():
    tree = ast.parse((ROOT / 'scheduler.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'MooncakeStoreScheduler')
    names = {'_lookup_align', 'start_lookup_prefetch', 'get_num_new_matched_tokens',
             'update_state_after_alloc', 'build_connector_meta', 'update_connector_output'}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in cls.body} == names
    ns = dict(MooncakeStoreConnectorMetadata=Meta, MooncakeStoreWorkerMetadata=type('WorkerMeta', (), {}),
              RequestTracker=Obj, LoadSpec=Obj, ReqMeta=Obj(from_request_tracker=lambda *a, **k: Obj(load_spec=k['load_spec'])),
              logger=logging.getLogger(__name__))
    mod = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias('annotations')], level=0), cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), '<C300 Store methods>', 'exec'), ns)
    obj = ns[cls.name]()
    obj.__dict__.update(kv_role='kv_both', save_decode_cache=False, lookup_async=True, load_async=True,
                        enable_lookup=True, enable_partial_hash_hits=True, _hash_block_size=512,
                        _block_size=2048, _store_group_ids=(0,), client=Store(), load_specs={},
                        _request_trackers={}, _unfinished_requests={}, _unfinished_request_ids=set(),
                        store_intermediate_checkpoints=False, _capacity_only=False,
                        _finished_partial_tail_metas={}, _finished_lookahead_metas={},
                        _pending_async_store_loads=set(), _load_failed_req_ids=set(),
                        _apply_current_save_block_ids=lambda *_: None, _reference_save_blocks=lambda _: None)
    return obj


def request(id):
    return Obj(request_id=id, skip_reading_external_kv=False, num_tokens=6000,
               num_prompt_tokens=6000, block_hashes=[b'same-prefix'])


def step(s, finished=()):
    return s.build_connector_meta(Obj(finished_req_ids=set(finished), preempted_req_ids=set(),
                                      scheduled_new_reqs=[], scheduled_cached_reqs=Obj(req_ids=[])))


def schedule(s, req, chosen=True):
    result = s.get_num_new_matched_tokens(req, 1024)
    s.update_state_after_alloc(req, Obj(get_block_ids=lambda **kw: ([1],)), result[0] if chosen else 0)
    return result, step(s).requests


def receive(s, *, finish=(), fail=()):
    s.update_connector_output(Obj(finished_recving=set(finish), failed_recving=set(fail),
                                  kv_connector_worker_meta=None))


class StoreFallbackTest(unittest.TestCase):
    def setUp(self):
        self.s = scheduler()
        self.req = request('r')

    def issue(self):
        result, rows = schedule(self.s, self.req)
        self.assertEqual(result, (3072, True))
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].load_spec.can_load)
        self.assertEqual(self.s._pending_async_store_loads, {'r'})

    def test_failure_stops_shared_reads_for_this_request_only(self):
        self.issue()
        with self.assertLogs(__name__, 'WARNING'):
            receive(self.s, finish=('r',), fail=('r',))
        self.s.start_lookup_prefetch(self.req)
        self.assertEqual(self.s.client.prefetches, [])
        self.assertEqual(schedule(self.s, self.req), ((0, False), []))
        self.assertEqual(self.s.client.lookups, ['r'])
        self.assertFalse(self.s._pending_async_store_loads)
        self.assertEqual(schedule(self.s, request('same-prefix'))[0], (3072, True))

    def test_failure_before_all_ranks_drain(self):
        self.issue()
        with self.assertLogs(__name__, 'WARNING'):
            receive(self.s, fail=('r',))
        self.assertEqual(self.s._pending_async_store_loads, {'r'})
        receive(self.s, finish=('r',))
        self.assertFalse(self.s._pending_async_store_loads)
        self.assertEqual(schedule(self.s, self.req), ((0, False), []))

    def test_direct_pd_failure_not_attributed_to_store(self):
        self.assertEqual(schedule(self.s, self.req, chosen=False)[1], [])
        receive(self.s, finish=('r',), fail=('r',))
        self.assertEqual(self.s._load_failed_req_ids, set())
        self.issue()

    def test_success_and_cancel_cleanup(self):
        self.issue()
        receive(self.s, finish=('r',))
        self.assertFalse(self.s._pending_async_store_loads)
        self.issue()
        step(self.s, finished=('r',))
        receive(self.s, finish=('r',), fail=('r',))
        self.assertFalse(self.s._pending_async_store_loads or self.s._load_failed_req_ids)


if __name__ == '__main__':
    unittest.main(verbosity=2)
