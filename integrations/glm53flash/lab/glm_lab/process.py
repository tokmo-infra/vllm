# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated CUDA process recovery oracle. Never target a serving PID."""

import argparse
import contextlib
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path


def worker(pipe, root, rank, size):
    import torch
    from safetensors import safe_open

    if torch.accelerator.device_count() != size:
        raise ValueError("expose only the selected isolated GPUs")
    torch.accelerator.set_device_index(rank)
    shards = []
    if size > 1:
        # Capacity experiment, not vLLM expert placement. Retain entire shard bytes.
        parts = sorted(
            set(
                json.loads((root / "model.safetensors.index.json").read_bytes())[
                    "weight_map"
                ].values()
            )
        )
        for part_name in parts[rank::size]:
            path = root / part_name
            view = torch.from_file(
                str(path), size=path.stat().st_size, dtype=torch.uint8
            )
            shards.append(view.cuda())
        if not shards:
            raise ValueError("no shards for rank")
    name = "lm_head.weight"
    part = json.loads((root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ][name]
    with safe_open(root / part, framework="pt", device="cpu") as file:
        weight = file.get_tensor(name).cuda()
    if weight.dtype != torch.bfloat16:
        raise ValueError("expected BF16 head")
    x = torch.ones((1, weight.shape[1]), device="cuda", dtype=weight.dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.mm(x, weight.T)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = torch.mm(x, weight.T)
        while (phase := pipe.recv()) is not None:
            x.copy_((torch.arange(x.numel(), device=x.device) + phase).sin())
            graph.replay()
            if (
                not torch.equal(out, torch.mm(x, weight.T))
                or not torch.isfinite(out).all().item()
            ):
                raise RuntimeError("graph output mismatch")
            raw = out.view(torch.uint8).cpu().numpy().tobytes()
            samples = [
                hashlib.sha256(s[::65536].cpu().numpy().tobytes()).hexdigest()
                for s in shards
            ]
            torch.accelerator.synchronize()
            pipe.send(
                dict(
                    sha256=hashlib.sha256(raw).hexdigest(),
                    weight_bytes=weight.nbytes,
                    shard_bytes=sum(s.numel() for s in shards),
                    samples=samples,
                )
            )


@contextlib.contextmanager
def child(root, rank, size):
    ctx = mp.get_context("spawn")
    parent, other = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(other, root, rank, size))
    proc.start()
    other.close()

    def run(phase):
        parent.send(phase)
        if not parent.poll(180):
            raise TimeoutError("GPU oracle did not respond")
        return parent.recv()

    try:
        yield proc.pid, run
        parent.send(None)
        proc.join(15)
        if proc.exitcode != 0:
            raise RuntimeError("unclean child exit")
    finally:
        parent.close()
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        proc.close()


@contextlib.contextmanager
def group(root, size):
    with contextlib.ExitStack() as stack:
        children = [stack.enter_context(child(root, i, size)) for i in range(size)]
        yield (
            [pid for pid, _ in children],
            lambda phase: [run(phase) for _, run in children],
        )


def exercise(root, size):
    from vllm.utils.cuda_process_checkpoint import CudaProcessCheckpoint

    events = []
    t = time.monotonic()
    with group(root, size) as (old, run):
        expected = [run(0), run(1)]
        first_s = time.monotonic() - t
        if expected[0] == expected[1]:
            raise RuntimeError("constant output")
        with contextlib.closing(
            CudaProcessCheckpoint(lambda **row: events.append(row))
        ) as cp:
            t = time.monotonic()
            cp.suspend(old)
            suspended = time.monotonic()
            cp.resume()
            if [run(0), run(1)] != expected:
                raise RuntimeError("restored graph or state differs")
            verified = time.monotonic()
        start = time.monotonic()
    with group(root, size) as (new, run):
        if set(old) & set(new) or [run(0), run(1)] != expected:
            raise RuntimeError("replacement did not reproduce logits")
        elapsed = time.monotonic() - start
    return dict(
        scope="isolated_lm_head" if size == 1 else "shard_residency_and_lm_head",
        original=old,
        replacement=new,
        first_s=first_s,
        suspend_s=suspended - t,
        resume_to_verified_s=verified - suspended,
        stop_to_fresh_verified_s=elapsed,
        events=events,
        outputs=expected,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--gpus", type=int, choices=(1, 8), default=1)
    args = p.parse_args()
    print(json.dumps(exercise(args.model, args.gpus)))
