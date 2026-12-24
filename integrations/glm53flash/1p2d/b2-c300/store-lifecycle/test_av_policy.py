# SPDX-License-Identifier: Apache-2.0
"""Check DFlash bands, mixed batches and admission budgets against CPU staging."""

import ast
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
KEY = "vllm/v1/worker/gpu/spec_decode/adaptive_verification.py"


def methods(source):
    (cls,) = [
        x
        for x in ast.parse(source).body
        if isinstance(x, ast.ClassDef) and x.name == "AdaptiveVerificationManager"
    ]
    body = [
        x
        for x in cls.body
        if isinstance(x, ast.FunctionDef)
        and x.name
        in (
            "get_num_tokens",
            "glm_fill",
            "record_confidences",
            "add_request",
            "_read_lab_policy",
            "_glm_banded_rows",
            "_draftlab_mixed_rows",
        )
    ]
    group = NS(broadcast_object=lambda x, src: x)
    ctx = dict(np=np, get_tp_group=lambda: group)
    code = compile(
        ast.Module(body=body, type_ignores=[]),
        KEY,
        "exec",
        flags=__import__("__future__").annotations.compiler_flag,
    )
    exec(code, ctx)
    return NS(**{f.name: ctx[f.name] for f in body})


def check_bands(src):
    manager = type("Manager", (), vars(methods(src)))()
    manager._glm_skip_stale = manager._draftlab_mix = True
    manager._max_total_logits = 192
    manager.num_speculative_steps = 5
    targets = {
        4: (96, 96, 96),
        5: (96, 104, 104),
        6: (100,) * 3,
        7: (104,) * 3,
        8: (112,) * 3,
    }
    with tempfile.TemporaryDirectory() as tmp:
        policy = Path(tmp) / "verify"
        manager._lab_policy = policy
        for mode in range(2, 9):
            policy.write_text(f"30 30 {mode}")
            manager._lab_next_read = 0
            manager._read_lab_policy()
            assert manager._load_bands == mode
            for n in range(9, 65):
                rows = manager._glm_banded_rows(n)
                assert 3 * n <= rows <= 4 * n
                if mode in targets and 30 <= n <= 32:
                    assert rows == targets[mode][n - 30]
                else:
                    cap = 80 if mode >= 3 and n <= 22 else 96
                    assert rows == min(4 * n, max(cap, (33 * n + 5) // 10))
        # Mode 8: never inflate the scheduled work to reach the 112-row graph.
        for live, expected in ((15, 107), (16, 112), (17, 112), (31, 112)):
            drafts = np.where(np.arange(32) < live, 5, 0)
            manager._fair = False
            manager._batch_budget = (
                dict(enumerate(drafts)),
                dict.fromkeys(range(32), 1),
                5 * live,
            )
            planned = 32 + 5 * live
            assert manager._draftlab_mixed_rows(planned, drafts, drafts > 0) == planned
            assert (
                manager._draftlab_mixed_rows(planned, drafts, drafts == 0) == expected
            )
            assert manager.glm_fill(32, expected, 192) == planned
    print("DFlash bands: 392 cases; mixed capacity and prefill guards OK")


def check(src):
    check_bands(src)
    ref, candidate = methods(src), methods(src)
    rng = np.random.default_rng(42)
    ids = {str(i): int(j) for i, j in enumerate(rng.permutation(32))}
    shared = dict(
        num_speculative_steps=5,
        num_bonus_tokens=1,
        req_states=NS(
            req_id_to_index=ids,
            num_computed_tokens_np=np.arange(32),
            prefill_len=NS(np=np.full(32, 8)),
        ),
        cost_tables=(rng.random(33), rng.random(513)),
        _stale_idx=0,
        _glm_next_read=float("inf"),
    )
    slots = [NS(np=rng.random((32, 5), dtype=np.float32))]
    count = 0
    for on, fast in [(False, False), (True, False), (True, True)]:
        with patch.dict(os.environ, {"GLM_AV2": str(int(on))}):
            shared.update(
                _glm_adaptive=on,
                _glm_draining=False,
                _glm_smooth=True,
                _glm_config_dir=None,
                _glm_tail_ease=False,
                _lab_policy=None,
                _load_bands=0,
                _draftlab_mix=False,
                _fair=False,
            )
            a = NS(**shared, _glm_skip_stale=False, _stale_confidences=slots)
            b = NS(
                **shared,
                _glm_skip_stale=fast,
                _stale_confidences=None if fast else slots,
            )
            for n in [*range(1, 33), 9, 8, 9]:
                for kind in ("full", "partial", "mixed", "no_drafts"):
                    draft = {str(i): [0] * 5 for i in range(n)}
                    if kind == "no_drafts":
                        draft.clear()
                    elif kind == "partial":
                        draft["0"] = [0, 0]
                    elif kind == "mixed":
                        draft.pop("0")
                    scheduled = {
                        str(i): len(draft.get(str(i), []))
                        + (8 if kind == "mixed" and i == 0 else 1)
                        for i in range(n)
                    }
                    for width in (15, 20, 25, 30, 33, 45):
                        for limit in (n, n * 2 + 1, n * 5, 192):
                            for state in (a, b):
                                state._glm_width = width
                                state._gain = width / 1000
                                state._max_total_logits = limit
                            x = ref.get_num_tokens(a, scheduled, draft)
                            y = candidate.get_num_tokens(b, scheduled, draft)
                            assert (x, a._batch_budget, a._fair) == (
                                y,
                                b._batch_budget,
                                b._fair,
                            )
                            padded = min(256, (x // 8 + 1) * 8)
                            assert ref.glm_fill(a, n, x, padded) == candidate.glm_fill(
                                b, n, y, padded
                            )
                            assert a._batch_budget == b._batch_budget
                            count += 1

    # Missing ring fields in fast mode make accidental host access fail immediately.
    class Array(np.ndarray):
        def fill_(self, v):
            self.fill(v)

    device = np.zeros((32, 5), np.float32).view(Array)
    b._confidence_probs = device
    ref_probs = device.copy()
    for n in (4, 9, 8, 32, 1):
        idx = rng.permutation(32)[:n]
        probs = rng.random((32, 5), dtype=np.float32)
        candidate.record_confidences(b, probs, NS(num_reqs=n, idx_mapping=idx))
        ref_probs[idx] = probs[:n]
        np.testing.assert_array_equal(device, ref_probs)
        candidate.add_request(b, idx[-1])
        ref_probs[idx[-1]] = 1
        np.testing.assert_array_equal(device, ref_probs)
    print("CPU policy comparisons:", count, "slot updates/resets: 5 pairs")


if __name__ == "__main__":
    check((ROOT / KEY).read_bytes().decode())
