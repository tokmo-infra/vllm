# SPDX-License-Identifier: Apache-2.0
import torch, triton, triton.language as tl
from pathlib import Path
from tempfile import TemporaryDirectory

directory = TemporaryDirectory()
p = "vllm/v1/worker/gpu/spec_decode/adaptive_verification.py"
s = Path(p).read_text()
s = s[
    s.index("@triton.jit\ndef _count_survival_at_least") : s.index(
        "def build_cost_tables_from_curves("
    )
]
(Path(directory.name) / "fair_kernel.py").write_text(
    "import torch,triton,triton.language as tl\n" + s
)
import sys

sys.path.insert(0, directory.name)
from fair_kernel import assign_draft_token_budget

torch.manual_seed(42)
cases = 0
for n in [9, 13, 20, 24, 28, 32]:
    for cap in [2.0, 2.25, 2.5, 2.8, 3.0, 3.2, 3.5, 4.0]:
        for gain in (0.0, 0.01, 0.03):
            p = torch.rand((32, 5), device="cuda")
            p[:4].zero_()
            p[5:7].fill_(1.0)
            req = torch.randperm(32, device="cuda", dtype=torch.int32)[:n]
            c = torch.full((n,), 5, dtype=torch.int32, device="cuda")
            progress = torch.arange(32, device="cuda", dtype=torch.int32) * 16
            prompt = torch.ones_like(progress)
            budget = round(n * cap)
            scratch = torch.empty(n * 5, dtype=torch.int32, device="cuda")
            assign_draft_token_budget(
                p, req, c, budget, scratch, progress, prompt, gain
            )
            assert (c >= 2).all() and (c <= 5).all() and c.sum().item() == budget
            v = scratch.view(n, 5)
            assert (v[:, 1:] <= v[:, :-1]).all()
            sel = torch.arange(5, device="cuda")[None, :] < c[:, None]
            assert v[sel].min() >= v[~sel].max()
            cases += 1
print("PASS", cases)
