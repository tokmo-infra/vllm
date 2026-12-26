# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline synthetic R1 checks for one idle SM120; no weights or service needed."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("/model/config.json"))
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if not args.run or not __debug__:
        raise SystemExit("Requires --run and assertions enabled")
    os.environ.update(
        DS1214_ROLE="decode",
        DS1214_KV_COMPACT="1",
        DS1214_KV_LAYOUT="fp4",
        DS1214_KV_SPLIT_R1="1",
        VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB="256",
        VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="256",
    )
    import torch as t

    from vllm.model_executor.layers import sparse_attn_indexer as idx
    from vllm.model_executor.layers.ds1214_select import score_selected
    from vllm.utils.deep_gemm import get_num_sms
    from vllm.v1.worker.workspace import init_workspace_manager

    cfg = json.loads(args.config.read_text())
    cfg = cfg.get("text_config") or cfg
    block, count = cfg["candidate_block_size"], cfg["candidate_topk_blocks"]
    assert (
        cfg["index_topk"] == 512
        and cfg["index_n_heads"] == 32
        and cfg["index_head_dim"] == 128
    )
    assert (
        idx._KV21_SPLIT
        and t.accelerator.device_count() == 1
        and t.cuda.get_device_capability() == (12, 0)
    )
    assert t.accelerator.get_memory_info()[0] > 12 << 30
    M, D = 1 << 20, t.device("cuda", 0)
    init_workspace_manager(D)
    sms = get_num_sms()
    assert (block, count) == (8, 2048)

    def check(n, cache):
        # One PAGE64 source and a different consumer. Schedule is refreshed for
        # every replay; the split op must regenerate its own two local schedules.
        r = t.arange(n, device=D, dtype=t.int32)
        lens = t.full((n, 1), 131071, device=D, dtype=t.int32)
        table = t.randint(len(cache), (n, M // 64), dtype=t.int32, device=D)
        sched = idx.get_paged_mqa_logits_metadata(lens, 64, sms)
        decode = idx.DeepSeekV32IndexerDecodeMetadata(
            table, lens, t.ones_like(r), False, sched
        )
        meta = idx.DeepseekV32IndexerMetadata(
            lens.view(-1), M, r, n, n, 0, 0, decode=decode
        )
        q = t.randn(2, n, 32, 128, device=D).to(t.float8_e4m3fn)
        weights = t.randn(2, n, 32, device=D)
        original = idx.fp8_fp4_paged_mqa_logits
        calls = []

        def observed(*a, **kw):
            logits = original(*a, **kw)
            calls.append((logits.shape[0], logits.stride(0)))
            return logits

        def capture(enabled):
            outputs = [t.empty((n, 512), device=D, dtype=t.int32) for _ in range(2)]
            candidates = t.empty((n, count), device=D, dtype=t.int32)

            def step():
                sched.copy_(idx.get_paged_mqa_logits_metadata(lens, 64, sms))
                for i in range(2):
                    idx.sparse_attn_indexer(
                        q[i],
                        "k",
                        cache,
                        q[i],
                        None,
                        None,
                        weights[i],
                        128,
                        "ue8m0",
                        512,
                        128,
                        M,
                        M,
                        outputs[i],
                        True,
                        False,
                        False,
                        "",
                        candidate_blocks=candidates,
                        candidate_block_size=block,
                        candidate_write=i == 0,
                    )

            with (
                patch.object(idx, "_KV21_SPLIT", enabled),
                patch.object(idx, "_DS1214_MASK", n <= 224),
            ):
                for _ in range(2):
                    step()
                calls.clear()
                t.accelerator.synchronize()
                g = t.cuda.CUDAGraph()
                with t.cuda.graph(g, stream=t.cuda.current_stream()):
                    step()
            expected = [n, n]
            if enabled and 160 < n <= 224:
                expected = [n]  # Only the candidate source is dense.
            elif enabled and n > 224:
                first = {225: 128, 256: 128, 320: 160, 399: 208, 400: 208}[n]
                expected = [first, n - first] * 2
            assert calls == [(rows, M) for rows in expected], calls
            return g, [candidates, *outputs]

        with (
            patch.object(
                idx,
                "get_forward_context",
                lambda: SimpleNamespace(attn_metadata={"k": meta}),
            ),
            patch.object(idx, "fp8_fp4_paged_mqa_logits", observed),
        ):
            a, b = capture(False), capture(True)
        for kind in ("short", "cross", "long", "ties", "empty_tail"):
            if kind == "short":
                values = (r * 997) % 13001
            elif kind == "cross":
                values = (r * 31) % 777 + 128 * 42000 // n
            else:
                values = 30001 + (r * 13037) % 247000
                values[0], values[-1] = M, M - 1
                if kind == "empty_tail":
                    values[n // 2 :] = 0
            lens.copy_(values[:, None])
            table.random_(0, len(cache))
            if kind == "ties":
                weights.zero_()
            else:
                weights.normal_()
            # Compare pre-mask FP32 bits, ignoring the unwritten tail. This extra
            # comparison is eager; the graph comparison below checks final outputs.
            if n in (225, 400) and kind in ("cross", "long", "empty_tail"):

                def score(lo, hi):
                    seq = lens[lo:hi]
                    schedule = idx.get_paged_mqa_logits_metadata(seq, 64, sms)
                    return original(
                        (q[0, lo:hi, None], None),
                        cache.unsqueeze(-2),
                        weights[0, lo:hi],
                        seq,
                        table[lo:hi],
                        schedule,
                        M,
                        logits_dtype=t.float32,
                    )

                full = score(0, n)
                col = t.arange(M, device=D, dtype=t.int32)
                for lo, hi in idx._decode_chunk_ranges(n, M, 896 * M, 4):
                    part = score(lo, hi)
                    for i in range(lo, hi, 16):
                        j = min(i + 16, hi)
                        delta = part[i - lo : j - lo].view(t.int32) != full[i:j].view(
                            t.int32
                        )
                        assert not (delta & (col < lens[i:j])).any(), (
                            n,
                            kind,
                            "logits bits",
                            i,
                        )
                    del part
                del full

            def replay(pair):
                graph, outputs = pair
                for x in outputs:
                    x.fill_(-333)
                graph.replay()
                return [x.cpu() for x in outputs]

            ref = replay(a)
            tests = [
                ("baseline-repeat", replay(a)),
                ("split", replay(b)),
                ("split-repeat", replay(b)),
            ]
            for _, res in tests:
                assert t.equal(ref[0], res[0]), (n, kind, "candidate mismatch")
            for stage in (1, 2):
                score = original(
                    (q[stage - 1, :, None], None),
                    cache.unsqueeze(-2),
                    weights[stage - 1],
                    lens,
                    table,
                    sched,
                    M,
                    logits_dtype=t.float32,
                )
                if stage == 2:
                    ids = ref[0].to(D)
                    idx._ds1214_mask(score, lens.view(-1), ids, block)
                    if 160 < n <= 224:
                        actual = score_selected(
                            q[1, :, None],
                            cache.unsqueeze(-2),
                            weights[1],
                            lens,
                            table,
                            ids,
                            M,
                        )
                        assert actual is not None, (
                            "selected kernel not installed or wrong layout"
                        )
                        cols = t.arange(M, device=D, dtype=t.int32)
                        for start in range(0, n, 16):
                            s = slice(start, start + 16)
                            mismatch = actual[s].view(t.int32) != score[s].view(t.int32)
                            assert not (mismatch & (cols < lens[s])).any(), (
                                n,
                                kind,
                                "selected logits",
                                start,
                            )
                        del actual

                def scores(x, score, stage=stage, kind=kind):
                    ix = x.to(D).long()
                    valid = (ix >= 0) & (ix < lens)
                    assert not ((ix != -1) & ~valid).any(), (n, kind, stage, "indices")
                    ids = ix.sort().values
                    assert not (
                        (ids[:, 1:] == ids[:, :-1]) & (ids[:, 1:] >= 0)
                    ).any(), (n, kind, stage, "dupes")
                    return (
                        score.gather(1, ix.clamp_min(0))
                        .masked_fill(~valid, -t.inf)
                        .sort()
                        .values
                    )

                refv = scores(ref[stage], score)
                for label, res in tests:
                    v = scores(res[stage], score)
                    if not t.equal(refv, v):
                        raise AssertionError(
                            (n, kind, stage, label, "selected score mismatch")
                        )
                del score
            print(n, kind, "checked", flush=True)

    with t.inference_mode(), t.cuda.stream(t.cuda.Stream()):
        t.manual_seed(1214)
        raw = t.full((16384, 67584), 171, dtype=t.uint8, device=D)
        page = raw[:, 59136:]
        page[:, :8192].copy_(
            t.randn((len(raw), 8192), device=D).to(t.float8_e4m3fn).view(t.uint8)
        )
        page[:, 8192:].view(t.float32).uniform_(0.01, 0.1)
        cache = page.view(-1, 64, 132)
        before = raw.clone()
        for rows in (160, 161, 192, 224, 225, 256, 320, 399, 400):
            check(rows, cache)
            assert t.equal(raw, before), "cache mutation"
            t.accelerator.empty_cache()
        t.accelerator.synchronize()
    print("Synthetic R1 graph checks only. No EP16 capacity or throughput result.")


if __name__ == "__main__":
    main()
