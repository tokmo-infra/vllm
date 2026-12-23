# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the GLM P sender under allocation pressure."""
import ast
import logging
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

source = Path(__file__).parent / 'p-overlays/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py'
logger = logging.getLogger(__name__)
MOONCAKE_NO_AVAILABLE_HANDLE = -200
nodes = [n for n in ast.walk(ast.parse(source.read_bytes()))
         if isinstance(n, ast.FunctionDef) and n.name in ('_retry_pressure_put', '_sum_batch_bytes', '_retry_transient_reads')]
exec(compile(ast.Module(nodes, []), str(source), 'exec'))


class PressureTest(unittest.TestCase):
    def setUp(self):
        self.s = Mock(_pressure_retry_after=0.0, replicate_config=SimpleNamespace(group_ids=[1, 2, 3]))
        self.s.is_live_store_job.return_value = True

    def test_read_requires_fences_and_exact_size(self):
        args = (self.s, ['a', 'b', 'c'], [[1], [2], [3]], [[11], [22], [33]], [11, -800, -901])
        self.s.store.has_guarded_classic_rdma_store_buffers.return_value = True
        self.s.store.has_guarded_classic_rdma_store_file_reads.return_value = False
        self.assertEqual(_retry_transient_reads(*args), args[-1])
        self.s.store_service.get.assert_not_called()
        self.s.store.has_guarded_classic_rdma_store_file_reads.return_value = True
        self.s.store_service.get.return_value = [22, 32]
        self.assertEqual(_retry_transient_reads(*args), [11, 22, -901])
        self.s.store_service.get.assert_called_once_with(['b', 'c'], [[2], [3]], [[22], [33]])
        self.s.store_service.get.return_value = [22]
        self.assertEqual(_retry_transient_reads(*args), args[-1])
        self.s.store_service.get.return_value = [22, 33]
        self.assertEqual(_retry_transient_reads(*args), [11, 22, 33])

    def test_disk_handle_exhaustion_retries_only_failed_key_once(self):
        self.s.store.has_guarded_classic_rdma_store_buffers.return_value = True
        self.s.store.has_guarded_classic_rdma_store_file_reads.return_value = True
        args = (self.s, ['hit', 'disk'], [[1], [2]], [[11], [22]], [11, -200])
        self.s.store_service.get.return_value = [-200]
        self.assertEqual(_retry_transient_reads(*args), [11, -200])
        self.s.store_service.get.assert_called_once_with(['disk'], [[2]], [[22]])
        self.s.store_service.get.return_value = [22]
        self.assertEqual(_retry_transient_reads(*args), [11, 22])

    def test_eviction_covers_slow_master_and_keeps_groups(self):
        elapsed = [0.0]
        def tick(n):
            elapsed[0] += n
        def put(keys, addrs, sizes, config):
            if elapsed[0] < 0.413:
                self.assertEqual(config.group_ids, [1, 2, 3])
                tick(0.040)
                return [0, -200, -7]
            self.assertEqual((keys, addrs, sizes, config.group_ids), (['b'], [[2]], [[22]], [2]))
            return [0]
        self.s.store_service.put.side_effect = put
        with patch.object(time, 'monotonic', lambda: elapsed[0]), patch.object(time, 'sleep', tick):
            self.assertEqual(self.retry([-200]*3), [0, 0, -7])
        self.assertAlmostEqual(elapsed[0], .550)
        self.assertEqual(self.s.replicate_config.group_ids, [1, 2, 3])
        self.assertEqual([c.args[2] for c in self.s._record_operation.call_args_list], [3, 1])

    @patch.object(time, 'sleep')
    def test_cancel_while_waiting_for_second_retry(self, sleep):
        self.s.is_live_store_job.side_effect = [True, True, False]
        self.s.store_service.put.return_value = [0, -200]
        self.assertEqual(self.retry([-200, 0, -200]), [0, 0, -200])
        self.s.store_service.put.assert_called_once()

    @patch.object(time, 'sleep')
    def test_persistent_pressure_stops_and_throttles(self, sleep):
        self.s.store_service.put.return_value = [-200]
        for _ in range(2):
            self.assertEqual(self.retry([0, -200, 0]), [0, -200, 0])
        self.assertEqual(self.s.store_service.put.call_count, 2)
        self.assertEqual(sleep.call_count, 2)

    @patch.object(time, 'sleep')
    def test_no_late_retry_after_slow_rpc(self, sleep):
        clock = [100.0]
        def stalled(*args):
            clock[0] += 1
            return [-200]
        self.s.store_service.put.side_effect = stalled
        with patch.object(time, 'monotonic', lambda: clock[0]):
            self.assertEqual(self.retry([0, -200, 0]), [0, -200, 0])
        self.s.store_service.put.assert_called_once()

    def retry(self, codes):
        return _retry_pressure_put(self.s, object(), ['a', 'b', 'c'],
                                   [[1], [2], [3]], [[11], [22], [33]], [1, 2, 3], codes)

    @patch.object(time, 'sleep')
    def test_partial_and_cooldown(self, sleep):
        def put(keys, addrs, sizes, config):
            self.assertEqual((keys, addrs, sizes, config.group_ids), (['b'], [[2]], [[22]], [2]))
            return [0]
        self.s.store_service.put.side_effect = put
        self.assertEqual(self.retry([0, -200, -7]), [0, 0, -7])
        self.assertEqual(self.s.replicate_config.group_ids, [1, 2, 3])
        self.assertEqual(self.retry([0, -200, -7]), [0, -200, -7])
        sleep.assert_called_once()
        self.s.store_service.put.assert_called_once()

    @patch.object(time, 'sleep')
    def test_retired_and_unrelated(self, sleep):
        self.assertEqual(self.retry([0, -1, 0]), [0, -1, 0])
        sleep.assert_not_called()
        self.s.is_live_store_job.side_effect = [True, False]
        self.assertEqual(self.retry([-200, 0, 0]), [-200, 0, 0])
        self.s.store_service.put.assert_not_called()

    @patch.object(time, 'sleep')
    def test_fail_closed(self, sleep):
        for response in ([-200], [], RuntimeError()):
            self.s._pressure_retry_after = 0
            self.s.store_service.put.side_effect = [response]
            self.assertEqual(self.retry([0, -200, 0]), [0, -200, 0])
            self.assertEqual(self.s.replicate_config.group_ids, [1, 2, 3])
            self.assertEqual(self.s._record_operation.call_args.kwargs['num_failed_keys'], 1)


if __name__ == '__main__':
    unittest.main()
