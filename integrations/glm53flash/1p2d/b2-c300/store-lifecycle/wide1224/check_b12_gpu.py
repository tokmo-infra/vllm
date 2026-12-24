# SPDX-License-Identifier: Apache-2.0
"""Standalone fast256 GPU check + per-shape paired graph benchmark."""

import argparse
import json
from pathlib import Path
from statistics import median

from b12_shapes import ENV, PROJECTIONS, SHAPES, token

PAIRS = 12
OPS = 16
REPLAYS = 8


def summarize(shape, samples):
    cut, b12 = zip(*samples)
    gains = [1 - b / a for a, b in samples]
    wins = sum(g > 0 for g in gains)
    gain = median(gains)
    # Reject unstable speedups and tiny absolute deltas. Controls never enter the list.
    selected = (
        shape in SHAPES
        and len(samples) == PAIRS
        and wins >= 10
        and gain >= 0.05
        and median(b12) <= 0.95 * median(cut)
        and median(a - b for a, b in samples) >= 0.5
    )
    return dict(
        cutlass_us=round(median(cut), 3),
        b12x_us=round(median(b12), 3),
        paired_gain_pct=round(100 * gain, 2),
        wins=wins,
        selected=selected,
        pairs_us=[[round(a, 3), round(b, 3)] for a, b in samples],
    )


def run(shape, stream, verify_only):
    import torch
    from flashinfer import fp4_quantize

    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    m, n, k = shape
    torch.manual_seed(12240000 + m * 100000 + n + k)
    scale = torch.tensor([256.0], device="cuda", dtype=torch.float32)
    alpha = scale.pow(-2)

    def quant(rows):
        return fp4_quantize(
            torch.randn(rows, k, dtype=torch.bfloat16, device="cuda"), scale
        )

    x, sx = quant(m)
    w, sw = quant(n)

    def op(name):
        return flashinfer_scaled_fp4_mm(
            x, w, sx, sw, alpha, torch.bfloat16, backend=name
        )

    def compare(ref, got, stage):
        if any(y.shape != (m, n) or y.dtype != torch.bfloat16 for y in (ref, got)):
            raise ValueError((shape, stage, "incorrect shape or dtype"))
        a, b = ref.view(torch.int16), got.view(torch.int16)
        if not torch.isfinite(ref).all().item() or not torch.equal(a, b):
            raise ArithmeticError(
                dict(
                    shape=shape,
                    stage=stage,
                    different_bits_at_elements=(a != b).sum().item(),
                    max_abs=(ref.float() - got.float()).abs().max().item(),
                )
            )

    compare(op("cutlass"), op("b12x"), "eager")
    graphs, outputs = [], []
    for backend in ("cutlass", "b12x"):
        for _ in range(4):
            op(backend)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(OPS):
                y = op(backend)
        graphs.append(graph)
        outputs.append(y)
        for _ in range(3):
            graph.replay()
    stream.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for i in range(PAIRS):
        # Keep addresses fixed, including padded block-scale storage.
        data, scales = quant(m)
        x.copy_(data)
        sx.copy_(scales)
        ref = op("cutlass")
        pair = [0.0, 0.0]
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            g = graphs[j]
            g.replay()
            if not verify_only:
                start.record(stream)
                for _ in range(REPLAYS):
                    g.replay()
                end.record(stream)
                end.synchronize()
                pair[j] = start.elapsed_time(end) * 1000 / (OPS * REPLAYS)
                if not pair[j] > 0:
                    raise RuntimeError("invalid CUDA event timing")
        compare(ref, outputs[0], f"cutlass replay {i}")
        compare(ref, outputs[1], f"b12x replay {i}")
        if not verify_only:
            samples.append(pair)
    return dict(
        m=m,
        n=n,
        k=k,
        eager_equal=True,
        equal_replays=PAIRS,
        **(summarize(shape, samples) if samples else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controls", action="store_true", help="also measure 80/96; never tune these"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-only", action="store_true", help="eager + replay, no timing"
    )
    mode.add_argument(
        "--env-file", type=Path, help="create a new Docker env file on success"
    )
    args = parser.parse_args()
    import torch

    if torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("expected SM120")
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                ops=OPS,
                replays=REPLAYS,
                pairs=PAIRS,
            )
        ),
        flush=True,
    )
    shapes = list(SHAPES)
    if args.controls:
        shapes.extend((m, n, k) for n, k in PROJECTIONS for m in (80, 96))
    selected, failures = [], []
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        for shape in shapes:
            try:
                result = run(shape, stream, args.verify_only)
            except ArithmeticError as err:
                failures.append(shape)
                print(json.dumps(dict(error=str(err))), flush=True)
                continue
            print(json.dumps(result), flush=True)
            if result.get("selected"):
                selected.append(token(shape))
    if failures:
        raise SystemExit(f"bitwise check failed: {failures}; no env file generated")
    if not args.verify_only:
        line = ENV + "=" + ",".join(selected)
        print(line, flush=True)
        if args.env_file:
            with args.env_file.open("x") as f:
                print(line, file=f)


if __name__ == "__main__":
    main()
