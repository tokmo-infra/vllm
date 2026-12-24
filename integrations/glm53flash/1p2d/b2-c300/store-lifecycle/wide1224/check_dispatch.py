# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed selector on CPU, without importing vLLM or torch."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import b12_shapes as patch

KEY = "vllm/model_executor/kernels/linear/nvfp4/flashinfer.py"
TARGET = Path(__file__).resolve().parents[6] / KEY
START = "class FlashInferCutlassNvFp4LinearKernel("


def check(src):
    tree = ast.parse(src)
    (cls,) = [
        c
        for c in tree.body
        if isinstance(c, ast.ClassDef)
        and c.name == "FlashInferCutlassNvFp4LinearKernel"
    ]
    (expr,) = [
        kw.value
        for kw in ast.walk(cls)
        if isinstance(kw, ast.keyword) and kw.arg == "backend"
    ]
    choose = compile(ast.Expression(expr), KEY, "eval")
    cfg = src[src.index("import os as _low4_os") : src.index(START)]
    cfg = compile(cfg.replace("import os as _low4_os", ""), KEY, "exec")
    groups = {
        (4096, 2048): "shared",
        (4096, 4096): "shared",
        (4096, 12288): "dense",
        (24576, 4096): "dense",
        (4096, 8192): None,
        (2048, 4096): None,
    }
    cases = [(), patch.SHAPES, patch.SHAPES[::3]]
    count = 0
    for role, mode, wide, tracing, capability, selected in product(
        ("d", "p"), ("0", "both", "dense", "shared"), (0, 1), (0, 1), (100, 120), cases
    ):
        env = dict(GLM53_C300_ROLE=role, GLM_LOW4_B12=mode, GLM_WIDE_B12=str(wide))
        env[patch.ENV] = ",".join(map(patch.token, selected))
        mock = NS(
            compiler=NS(is_compiling=lambda tracing=tracing: tracing), bfloat16="bf16"
        )
        scope = dict(
            torch=mock,
            _low4_os=NS(environ=env, getenv=env.get),
            current_platform=NS(
                is_device_capability=lambda cc, capability=capability: cc == capability
            ),
        )
        exec(cfg, scope)
        for m, (n, k) in product(range(1, 194), groups):
            enabled = (
                role == "d"
                and not tracing
                and capability == 120
                and groups[n, k]
                and mode in ("both", groups[n, k])
            )
            old = m in (6, 12, 18, 24, 48) or (wide and m in (80, 96) and n == 4096)
            for dtype in ("bf16", "fp16") if m in patch.ROWS else ("bf16",):
                extra = wide and dtype == "bf16" and (m, n, k) in selected
                want = "b12x" if enabled and (old or extra) else "cutlass"
                qa = NS(data=NS(shape=(m, k // 2)), orig_dtype=dtype)
                got = eval(choose, scope, dict(qa=qa, output_size=n))
                if got != want:
                    raise ValueError((env, tracing, m, n, k, dtype, want, got))
                count += 1
    print("CPU dispatch OK:", count)


if __name__ == "__main__":
    check(TARGET.read_text())
