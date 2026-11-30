"""Execute the real planner and cap branches without importing GPU dependencies."""
from __future__ import annotations

import ast
import itertools
import unittest
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace as NS

class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    BLOCKED = auto()

class SchedulingPolicy(Enum):
    FCFS = auto()

class PauseState(Enum):
    UNPAUSED = auto()

root = Path(__file__).resolve().parent
tree = ast.parse((root/'overlays/vllm/v1/core/sched/scheduler.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Scheduler')
func = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
plan_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == '_FcfsPrefillGrants')
exec(compile(ast.Module(body=[plan_class, func['_plan_fcfs_prefill']], type_ignores=[]), '<planner>', 'exec'))
schedule = ast.unparse(func['schedule'])
assert 'num_eligible_reqs == 2' in schedule and '(not defer_prefills)' in schedule
for source in ('self._mamba_block_aligned_split(', 'self._reserve_prefill_lookahead(',
               'self._allocate_slots_with_hot_tail('):
    assert schedule.count(source) >= 2

body = func['schedule'].body
start = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'long_prefill_token_threshold'
                     for t in n.targets))
assert ast.unparse(body[start-1]) == 'num_eligible_reqs = num_running + num_waiting'
assert ast.dump(body[start-2]) == ast.dump(
    ast.parse('num_running, num_waiting = self.get_request_counts()').body[0]
)
get_counts = compile(ast.Module(body=[func['get_request_counts']], type_ignores=[]),
                     '<real queue counts>', 'exec')
exec(get_counts)
gate = compile(ast.Module(body=body[start-2:start+3], type_ignores=[]), '<real gate>', 'exec')

def req(i, length, running=False):
    return NS(request_id=str(i), num_prompt_tokens=length, num_tokens=length,
              num_computed_tokens=0, resumable=False, has_encoder_inputs=False,
              lora_request=None, num_stale_output_tokens=0, num_output_placeholders=0,
              spec_token_ids=[], status=RequestStatus.RUNNING if running else RequestStatus.WAITING,
              is_prefill_chunk=True, next_decode_eligible_step=0)


def fixture(*lengths, running=0):
    rs = [req(i, l, i < running) for i,l in enumerate(lengths)]
    return NS(running=rs[:running], waiting=rs[running:], policy=SchedulingPolicy.FCFS,
              _pause_state=PauseState.UNPAUSED, max_num_active_reqs=24,
              kv_holding_waiting=[], async_kv_waiting=[], num_waiting_for_streaming_input=0,
              cache_aware_window=0, current_step=1, _needs_no_more_steps=lambda r: False,
              vllm_config=NS(kv_transfer_config=NS(kv_connector='MultiConnector',
                kv_connector_extra_config={'connectors':[{'kv_connector':'MooncakeConnector',
                                                         'kv_role':'kv_producer'}]})),
              scheduler_config=NS(long_prefill_token_threshold=512))


def turn(s, *, enabled=True, tokens=1536, inputs=1536, draft=0, clip=None):
    rows = s.running + s.waiting
    s.adaptive_long_prefill_threshold = enabled
    s.scheduler_config.enable_chunked_prefill = True
    s.get_request_counts = lambda: get_request_counts(s)
    s._plan_fcfs_prefill = lambda *args: _plan_fcfs_prefill(s, *args)
    ns = dict(self=s, token_budget=tokens, input_budget=inputs,
              draft_slots=draft, defer_prefills=False)
    exec(gate, ns)
    cap = ns['long_prefill_token_threshold']
    plan = ns['prefill_grants']
    result=[]
    for i,r in enumerate(rows):
        limit = plan.claim(r.request_id, tokens, inputs, bool(result and result[0])) if plan else None
        if limit is None: limit = cap if len(rows)>1 else tokens
        n = max(0, min(limit, r.num_prompt_tokens-r.num_computed_tokens, tokens, inputs-draft))
        if clip and i in clip:
            n = min(n, clip[i])
        result.append(n)
        if n:
            tokens-=n
            inputs-=n+draft
    assert min(tokens, inputs)>=0
    return result


class BudgetTest(unittest.TestCase):
    def test_solo(self):
        self.assertEqual(turn(fixture(4000)), [1536])

    def test_two_long_head_first_tail_progress(self):
        for running in (0,1,2):
            self.assertEqual(turn(fixture(3000, 3000, running=running)), [768,768])

    def test_both_mixed_orders_and_queues(self):
        for running in (0,1,2):
            self.assertEqual(turn(fixture(3000,200,running=running)), [1336,200])
            self.assertEqual(turn(fixture(200,3000,running=running)), [200,1336])

    def test_final_one_token_reservation_with_waiting_and_running_tail(self):
        self.assertEqual(turn(fixture(3000,1,running=1)), [1535,1])
        s=fixture(3000,3000,running=2)
        s.running[1].num_computed_tokens=2999
        self.assertEqual(turn(s), [1535,1])

    def test_reduced_step_budget_keeps_native_path(self):
        s=fixture(2000,2000)
        self.assertIsNone(_plan_fcfs_prefill(s,1000,1536,0,768))
        self.assertIsNone(_plan_fcfs_prefill(s,768,1536,0,768))

    def test_three_and_deep_backlog_keep_512_cap(self):
        self.assertEqual(turn(fixture(3000,3000,3000)), [512]*3)
        self.assertEqual(turn(fixture(*([3000]*32))), [512]*3+[0]*29)

    def test_third_waiter_can_enter_next_legal_step(self):
        s=fixture(4000,4000,running=2)
        self.assertEqual(turn(s),[768,768])
        s.running[0].num_computed_tokens=768
        s.running[1].num_computed_tokens=768
        s.waiting.append(req(2,900))
        self.assertEqual(turn(s),[512,512,512])

    def test_twelve_short_requests_share_one_batch(self):
        self.assertEqual(turn(fixture(*([128]*13))),[128]*12+[0])

    def test_constraints_and_forward_only_reclaim(self):
        self.assertEqual(turn(fixture(3000,200),draft=2), [1332,200])
        self.assertEqual(turn(fixture(200,3000),draft=2), [200,1332])
        self.assertEqual(turn(fixture(200,3000),clip={0:0}), [0,768])
        self.assertEqual(turn(fixture(3000,3000),clip={0:128}), [128,768])
        self.assertEqual(turn(fixture(200,100)), [200,100])
        self.assertEqual(turn(fixture(3000,3000),tokens=1000), [768,232])

    def test_explicit_disabled(self):
        self.assertEqual(turn(fixture(200,3000),enabled=False), [200,512])

    def test_declines_special_paths(self):
        for field,value in [('kv_holding_waiting',[1]),('async_kv_waiting',[1]),
                            ('cache_aware_window',4),('max_num_active_reqs',1)]:
            s=fixture(1000,2000)
            setattr(s,field,value)
            self.assertIsNone(_plan_fcfs_prefill(s,1536,1536,0,768))
        s=fixture(1000,2000)
        s.waiting[1].status=RequestStatus.BLOCKED
        self.assertIsNone(_plan_fcfs_prefill(s,1536,1536,0,768))
        s=fixture(1000,2000)
        s.vllm_config.kv_transfer_config.kv_connector_extra_config['connectors'][0]['kv_role']='kv_consumer'
        self.assertIsNone(_plan_fcfs_prefill(s,1536,1536,0,768))

    def test_fifo_head_finishes_without_starving_next(self):
        s=fixture(2200,5000,running=2)
        for expected in ([768,768],[768,768],[664,872]):
            self.assertEqual(turn(s),expected)
            for r, n in zip(s.running,expected):
                r.num_computed_tokens+=n
        self.assertEqual(s.running[0].num_computed_tokens,2200)
        self.assertEqual(s.running[1].num_computed_tokens,2408)

if __name__ == '__main__':
    unittest.main()
