# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only admission, graph-plan, and IPC rollback tests."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from r6_sharedprecision import packing, policy, runtime, topology

ROOT = Path(__file__).resolve().parents[1]


def desc(rows, width, **kwargs):
    fields = dict(
        cg_mode=NS(name="FULL"),
        num_tokens=rows,
        num_reqs=rows // width,
        uniform_token_count=width,
        max_query_len=None,
        num_ubatches=1,
        num_active_loras=0,
    )
    return NS(**(fields | kwargs))


class Drafts(list):
    def __eq__(self, width):
        return NS(all=lambda: all(n == width for n in self))


class AdmissionTests(unittest.TestCase):
    def test_rank_local_experts_and_layout(self):
        for world in (2, 4, 8, 16):
            local = 512 // world
            self.assertEqual(packing.local_experts(world), local)
            for rank in range(world):
                members = packing.linear_expert_map(rank, world)
                self.assertEqual(len(members), 512)
                self.assertEqual(
                    members[rank * local : (rank + 1) * local], list(range(local))
                )
                self.assertEqual(members.count(-1), 512 - local)
            self.assertEqual(
                packing.layer_bytes(local), (8 + local * 8, local * 2764800)
            )
        for bad in (0, 1, 3, 6, 15, 32):
            with self.assertRaises(ValueError):
                packing.local_experts(bad)

    def test_actual_host_rank_and_directed_peer_veto(self):
        ranks = [2, 5]
        records = [
            dict(
                rank=i,
                global_rank=r,
                boot_id="host",
                uuid=str(i),
                blocked=[],
                choice=("mtp", 4),
                error=None,
            )
            for i, r in enumerate(ranks)
        ]
        self.assertIsNone(topology.topology_error(records, ranks))
        self.assertIn("order", topology.topology_error(records[::-1], ranks))
        for change, msg in (
            (dict(boot_id="different"), "same booted"),
            (dict(uuid="0"), "distinct physical"),
            (dict(blocked=["0"]), "1->0"),
            (dict(choice=("dflash", 6)), "configuration"),
            (dict(error="driver error"), "driver error"),
        ):
            with self.subTest(change=change):
                self.assertIn(
                    msg,
                    topology.topology_error([records[0], records[1] | change], ranks),
                )

    def test_mtp3_dflash_and_unsupported_method_preflight(self):
        group = NS(ranks=list(range(8)), rank_in_group=0, cpu_group=NS(rank=lambda: 0))
        state = NS(get_ep_group=lambda: group, get_dp_group=lambda: group)
        accelerator = NS(current_device_index=lambda: 0, device_count=lambda: 2)
        cuda = NS(
            get_device_capability=lambda _: (12, 0),
            get_device_properties=lambda idx: NS(uuid="GPU-" + "ab"[idx] * 32),
            can_device_access_peer=lambda src, dst: (src, dst) != (0, 1),
        )
        modules = {
            "torch": NS(accelerator=accelerator, cuda=cuda),
            "vllm": NS(envs=NS(VLLM_MOE_SKIP_PADDING=True)),
            "vllm.distributed.parallel_state": state,
        }
        pc = NS(
            enable_expert_parallel=True,
            expert_placement_strategy="linear",
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            enable_eplb=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            enable_fault_tolerance=False,
            use_ubatching=False,
            use_sequence_parallel_moe=False,
            enable_batch_sharded_sampling=False,
            eplb_config=NS(num_redundant_experts=0),
            all2all_backend="allgather_reducescatter",
        )
        cfg = NS(
            aux_output_config=NS(enabled=False),
            compilation_config=NS(
                mode=NS(name="NONE"), cudagraph_mode=NS(name="FULL_DECODE_ONLY")
            ),
        )
        work = NS(
            vllm_config=cfg,
            parallel_config=pc,
            dp_rank=0,
            pd_context_only=False,
            lora_config=None,
            model_config=NS(enable_sleep_mode=False),
            device=NS(type="cuda", index=0),
        )
        env = dict(
            R6_NATIVE_RUN="unit",
            VLLM_QWEN38_PD_ROLE="decode",
            R6_SHAREDPRECISION_MIN_KV_BLOCKS="1",
            R6_SHAREDPRECISION_MIN_FREE_MIB="1024",
        )
        with (
            patch.dict(sys.modules, modules),
            patch.dict(runtime.os.environ, env, clear=True),
            patch.object(runtime.Path, "read_text", return_value="1" * 32),
            patch.object(runtime, "file_sha", return_value=runtime.CHECKPOINT),
            patch.object(runtime, "STOCK_SOURCES", ()),
            patch.object(runtime, "load_author", return_value=(object(), ("a", "b"))),
        ):
            for world, method, steps in (
                (2, "mtp", 3),
                (4, "mtp", 3),
                (8, "dflash", 5),
                (16, "mtp", 1),
            ):
                group.ranks = list(range(world))
                cfg.speculative_config = NS(method=method)
                work.num_speculative_steps = steps
                native = runtime.NativeMoE(work)
                native.preflight()
                self.assertEqual(
                    (native.spec_method, native.width, native.buckets),
                    (method, steps + 1, ()),
                )
                self.assertEqual(native.local, 512 // world)
                self.assertEqual(native.blocked, ["b" * 32])
            for cfg.speculative_config in (None, NS(method="eagle3")):
                with self.assertRaisesRegex(
                    RuntimeError, "Unsupported D configuration"
                ):
                    runtime.NativeMoE(work).preflight()
            cfg.speculative_config = NS(method="mtp")
            cfg.compilation_config.cudagraph_mode.name = "PIECEWISE"
            with self.assertRaisesRegex(RuntimeError, "Unsupported D configuration"):
                runtime.NativeMoE(work).preflight()


class WidthTests(unittest.TestCase):
    def test_mtp3_auto_discovers_only_uniform_full_under_cap(self):
        native = self.native()
        descriptors = [desc(rows, 4) for rows in (8, 4, 48, 52)] + [
            desc(12, 4, max_query_len=4),
            desc(16, 4, num_ubatches=2),
            desc(24, 6),
        ]
        self.assertEqual(native.capture_buckets(descriptors, 4), (4, 8, 48))
        self.assertEqual(native.ipc, "still registered")

    def test_capture_plan_veto_releases_before_stock_capture(self):
        for buckets, descriptors, remote_veto in (
            ((), [], False),
            ((4, 8), [desc(4, 4)], False),
            ((), [desc(4, 4)], True),
        ):
            with self.subTest(buckets=buckets, descs=descriptors, veto=remote_veto):
                native = self.native(buckets)
                if remote_veto:
                    native.gather_startup = lambda x: [x, (False, (), 4, ())]
                with patch.object(native, "release_before_capture") as release:
                    self.assertEqual(native.capture_buckets(descriptors, 4), ())
                    release.assert_called_once()

    def test_short_draft_or_prefill_veto_and_stock_skip_bit_preserved(self):
        for width in (2, 4, 6, 8):
            state = NS(has_prefill=False, num_draft_tokens_np=Drafts([width - 1] * 2))
            kwargs = dict(
                dummy=False,
                profile=False,
                rows=width * 2,
                width=width,
                expected_width=width,
                max_bucket=policy.CAPACITY,
            )
            real = policy.local_vote(state, ["a", "b"], **kwargs)
            self.assertEqual(
                policy.decode_vote([real | 1, policy.NATIVE_OK | 1]), (True, True)
            )
            self.assertEqual(policy.decode_vote([real, 1]), (False, False))
            self.assertEqual(policy.decode_vote([policy.NATIVE_OK] * 2), (False, False))
            state.num_draft_tokens_np[-1] -= 1
            self.assertEqual(policy.local_vote(state, ["a", "b"], **kwargs), 0)
            state.num_draft_tokens_np[-1] += 1
            state.has_prefill = True
            self.assertEqual(policy.local_vote(state, ["a", "b"], **kwargs), 0)

    @staticmethod
    def native(buckets=()):
        native = runtime.NativeMoE.__new__(runtime.NativeMoE)
        native.width, native.buckets = 4, buckets
        native.worker = NS(adaptive_verification=None)
        native.ipc = "still registered"
        native.gather_startup = lambda x: [x, x]
        return native


class IPCFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "wrapper", ROOT / "kernel/sm120_fp4.py"
        )
        cls.wrapper = importlib.util.module_from_spec(spec)
        dist = NS()
        with patch.dict(
            sys.modules, {"torch": NS(distributed=dist), "torch.distributed": dist}
        ):
            spec.loader.exec_module(cls.wrapper)

    def test_rank_failure_stops_registration_and_closes_before_free(self):
        stages = [
            "init",
            "open_peers",
            "write_peer_probe",
            "check_peer_probe",
            "finish_peer_probe",
            "close_p2p_imports",
            "free_p2p_local",
        ]

        def assert_rollback(failing_stage):
            seen = []

            def stage(name):
                def do(*args):
                    seen.append(name)
                    return "local handle" if name == "init" else None

                return do

            def gather(value):
                return [
                    value,
                    (
                        None,
                        "remote failure" if seen[-1] == stages[failing_stage] else None,
                    ),
                ]

            ext = NS(**{name: stage(name) for name in stages})
            with self.assertRaises(self.wrapper.PeerUnavailable):
                self.wrapper.register_p2p(ext, (), gather)
            self.assertEqual(seen, stages[: failing_stage + 1] + stages[-2:])

        for failing_stage in range(5):
            with self.subTest(stage=stages[failing_stage]):
                assert_rollback(failing_stage)

    def test_failed_close_never_frees_export_or_downgrades(self):
        ext = NS(
            close_p2p_imports=lambda: None,
            free_p2p_local=lambda: self.fail("Unexpected free"),
        )
        native = runtime.NativeMoE.__new__(runtime.NativeMoE)
        native.ipc = NS(ext=ext)
        native.gather_startup = lambda x: [x, "remote close failed"]
        with self.assertRaisesRegex(RuntimeError, "Unsafe CUDA IPC rollback"):
            native.release_before_capture()


if __name__ == "__main__":
    unittest.main()
