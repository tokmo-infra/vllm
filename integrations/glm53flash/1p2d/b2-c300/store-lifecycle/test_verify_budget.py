# SPDX-License-Identifier: Apache-2.0
"""Exercise installed CPU bookkeeping at each actual graph extent, without loading vLLM."""

from pathlib import Path
import ast, textwrap, types

p = Path("vllm/v1/worker/gpu/spec_decode/adaptive_verification.py")
s = p.read_text()
tree = ast.parse(s)
(fn,) = [
    n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "glm_fill"
]
exec(textwrap.dedent(ast.get_source_segment(s, fn)))
ncases = 0
for n in range(1, 33):
    for width in [2, 2.5, 3, 3.5, 4, 5]:
        for padded in [*range(4, 129, 4), 144, 160, 192]:
            planned = n + round(width * n)
            if padded < planned:
                continue
            for cap in [planned, planned + 2, 192]:
                ctx = types.SimpleNamespace(
                    _max_total_logits=cap,
                    _fair=True,
                    _draftlab_mix=False,
                    _batch_budget=(
                        {i: 5 for i in range(n)},
                        {i: 1 for i in range(n)},
                        planned - n,
                    ),
                    num_speculative_steps=5,
                )
                actual = glm_fill(ctx, n, planned, padded)
                assert (
                    planned <= actual <= min(padded, cap, 6 * n)
                    and ctx._batch_budget[-1] + n == actual
                )
                assert actual == min(padded, cap, 6 * n)
                ctx._fair = False
                assert glm_fill(ctx, n, planned, padded) == planned
                ncases += 1
print("PASS", ncases)
