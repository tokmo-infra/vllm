# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rebuild selected target FULL buckets, never the draft or an EP group."""

import copy
import hashlib
import json

from .live import load_plugin


def choose(original, key):
    digest, sep, raw = key.partition(":")
    if (
        not sep
        or not raw
        or not all(s.isascii() and s.isdecimal() for s in raw.split(","))
    ):
        raise ValueError("expected SHA256:tokens[,tokens]")
    requested = [int(s) for s in raw.split(",")]
    if (
        len(requested) > 8
        or len(set(requested)) != len(requested)
        or min(requested) < 1
    ):
        raise ValueError("need 1..8 distinct positive token counts")
    selected = [d for d in original if d.num_tokens in requested]
    if len(selected) != len(requested) or {d.num_tokens for d in selected} != set(
        requested
    ):
        raise ValueError("ambiguous or missing FULL bucket")
    if any(d.num_ubatches != 1 or d.num_active_loras for d in selected):
        raise ValueError("DBO and LoRA not supported")
    return digest, sorted(selected, key=lambda d: -d.num_tokens)


class Counted:
    def __init__(self, graph):
        self.graph = graph
        self.calls = 0

    def replay(self):
        self.graph.replay()
        self.calls += 1


class GraphBank:
    def __init__(self, runner):
        self.runner = runner
        self.manager = runner.cudagraph_manager
        self.original = dict(self.manager.graphs)
        self.active = "baseline"
        self.pending = None
        self.saved = None

    def _prepare(self, key):
        import torch

        r = self.runner
        m = self.manager
        if (
            m is not r.cudagraph_manager
            or not self.original
            or r.lora_config is not None
            or r.pcp_manager is not None
            or m.ubatch_runner is not None
            or m.hidden_states is None
            or r.parallel_config.tensor_parallel_size != 1
            or r.parallel_config.enable_eplb
            or not (m.is_first_pp_rank and m.is_last_pp_rank)
        ):
            raise ValueError("requires static TP1 PP1 target FULL graphs")
        if key in ("baseline", "drop"):
            return ("reset", None)
        if self.saved is not None:
            if key != self.saved[0]:
                raise ValueError(
                    "only one alternate bank: drop it before preparing a new one"
                )
            return ("cached", None)
        digest, descs = choose(self.original, key)
        if torch.accelerator.get_memory_info()[0] < (2 << 30):
            raise ValueError("less than 2 GiB free for isolated pool")
        plugin = load_plugin(digest)
        # Construction and local validation must not issue distributed operations.
        plan = plugin.prepare(r.get_model(), tuple(d.num_tokens for d in descs))
        signature = json.dumps(
            [key, [repr(d) for d in descs], plan.signature], sort_keys=True
        )
        return (
            "capture:" + hashlib.sha256(signature.encode()).hexdigest(),
            (descs, plan, plugin),
        )

    def _capture(self, descs, plan, plugin):
        import torch

        from vllm.compilation.cudagraph_pool import capture_outside_cumem_pool
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.distributed.device_communicators import pynccl_allocator

        r = self.runner
        m = self.manager
        # Keep original output addresses for sampler and aux/draft consumers.
        # Never call release_graphs(): that also clears PIECEWISE wrappers.
        trial = copy.copy(m)
        trial.graphs = {}
        trial._capture_descs = {CUDAGraphMode.FULL: descs}
        trial.pool = torch.cuda.graph_pool_handle()
        old_pool = pynccl_allocator._graph_pool_id
        torch.accelerator.synchronize()
        try:
            with (
                set_current_vllm_config(r.vllm_config),
                capture_outside_cumem_pool(),
                plan.install() as counts,
            ):
                trial.capture(
                    r.model,
                    r.model_state,
                    r.input_buffers,
                    r.intermediate_tensors,
                    r.block_tables,
                    r.attn_groups,
                    r.kv_cache_config,
                    use_aux_hidden_state_outputs=r.use_aux_hidden_state_outputs,
                )
            torch.accelerator.synchronize()
            r.kv_connector.reset_capture_state()
        finally:
            pynccl_allocator.set_graph_pool_id(old_pool)
        if (
            set(trial.graphs) != set(descs)
            or trial.hidden_states is not m.hidden_states
            or trial.aux_hidden_states is not m.aux_hidden_states
            or set(counts) != {d.num_tokens for d in descs}
            or not all(counts.values())
        ):
            raise RuntimeError("incomplete capture or missing plugin execution")
        graphs = {d: Counted(g) for d, g in trial.graphs.items()}
        return graphs, json.dumps(counts, sort_keys=True), (trial, plan, plugin)

    def run(self, action, key):
        extra = {}
        if action == "prepare":
            self.pending = None
            name, code = self._prepare(key)
            self.pending = (key, code)
            extra["plan"] = name
        elif action == "discard":
            self.pending = None
        elif action in ("capture", "commit"):
            if not self.pending or self.pending[0] != key:
                raise RuntimeError("not prepared")
            if action == "capture":
                if not self.pending[1] or self.saved is not None:
                    raise RuntimeError("invalid capture phase")
                graphs, evidence, keep = self._capture(*self.pending[1])
                self.saved = (key, graphs, evidence, keep)
                self.pending = (key, None)
                extra["evidence"] = evidence
            else:
                if self.pending[1] is not None:
                    raise RuntimeError("missing capture")
                table = self.original.copy()
                if key not in ("baseline", "drop"):
                    if not self.saved or self.saved[0] != key:
                        raise RuntimeError("missing alternate")
                    table.update(self.saved[1])
                if key == "drop":
                    import torch

                    torch.accelerator.synchronize()
                self.manager.graphs = table
                if key == "drop":
                    self.saved = None
                self.active = "baseline" if key == "drop" else key
                self.pending = None
        else:
            if action != "status":
                raise ValueError("bad phase")
            extra["buckets"] = sorted(d.num_tokens for d in self.original)
        if self.saved:
            extra.update(
                cached=self.saved[0],
                replays={str(d.num_tokens): g.calls for d, g in self.saved[1].items()},
                captured=json.loads(self.saved[2]),
            )
        return dict(version=self.active, **extra)
