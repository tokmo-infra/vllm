# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single TP rank projection experiments outside the model's main graph."""

import os

from .live import Slot, load_plugin


class GraphHead:
    def __init__(self, runner, original, key):
        import torch

        model = runner.get_model()
        lm = getattr(model, "language_model", model)
        head = lm.lm_head
        weight = head.weight
        if (
            runner.parallel_config.tensor_parallel_size != 1
            or runner.batch_sharder is not None
            or runner.lora_config is not None
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or lm.logits_processor.soft_cap is not None
            or lm.logits_processor.scale != 1.0
        ):
            raise ValueError("expected TP1 unscaled BF16 lm_head")
        project = load_plugin(key).project
        self.original = original
        self.graphs = {}
        self.hits = self.misses = 0
        self.width = weight.size(1)
        self.device = weight.device
        vocab = lm.logits_processor.org_vocab_size
        # Only at an idle RPC boundary. Never capture attention, NCCL, KV or sampling.
        stream = torch.cuda.Stream(device=weight.device)
        torch.accelerator.synchronize(weight.device)
        with torch.cuda.stream(stream):
            for rows in (1, 2, 3, 4, 6):
                sample = torch.arange(
                    rows * self.width, dtype=torch.float32, device=weight.device
                ).view(rows, -1)
                x = sample.sin().to(weight.dtype)
                for _ in range(2):
                    project(weight, x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y = project(weight, x)[:, :vocab]
                for probe in (sample.cos(), (sample * 0.1).sin()):
                    x.copy_(probe)
                    graph.replay()
                    ref = original(x)
                    if (
                        ref.dtype != y.dtype
                        or not torch.isfinite(y).all().item()
                        or not torch.equal(y, ref)
                    ):
                        raise ValueError(f"logits mismatch at {rows} rows")
                self.graphs[rows] = (x, y, graph)
        stream.synchronize()

    def __call__(self, hidden_states):
        import torch

        h = hidden_states
        item = self.graphs.get(h.shape[0])
        if (
            item is None
            or h.ndim != 2
            or h.size(1) != self.width
            or h.dtype != torch.bfloat16
            or h.device != self.device
            or not h.is_contiguous()
            or torch.cuda.is_current_stream_capturing()
        ):
            self.misses += 1
            return self.original(h)
        x, y, graph = item
        x.copy_(h)
        graph.replay()
        self.hits += 1
        # Samplers may modify logits in place, and output processing is async.
        return y.clone()

    def stats(self):
        return dict(replays=self.hits, fallback=self.misses, graphs=len(self.graphs))


class LabWorker:
    def lab_graph_step(self, action, key):
        import torch

        from .bank import GraphBank

        if os.getenv("GLM_LAB_RESIDENT") != "1":
            raise RuntimeError("not a lab replica")
        with torch.inference_mode():
            if not hasattr(self, "_lab_bank"):
                self._lab_bank = GraphBank(self.model_runner)
            return dict(worker_pid=os.getpid(), **self._lab_bank.run(action, key))

    def lab_gpu_step(self, action, key):
        import torch

        if os.getenv("GLM_LAB_RESIDENT") != "1":
            raise RuntimeError("not a lab replica")
        try:
            with torch.inference_mode():
                runner = self.model_runner
                if not hasattr(self, "_lab_head"):
                    self._lab_head = Slot(
                        runner.model_state,
                        "compute_sample_logits",
                        lambda fn, k: GraphHead(runner, fn, k),
                    )
                if action in ("commit", "discard"):
                    torch.accelerator.synchronize()
                return dict(worker_pid=os.getpid(), **self._lab_head.run(action, key))
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:160]}
