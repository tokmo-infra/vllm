# SPDX-License-Identifier: Apache-2.0
import runpy, torch, os

os.environ["GLM_TRUST3"] = "1"
os.environ["GLM53_C300_ROLE"] = "d"
x = runpy.run_path("vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py")
E = x["OnlineAcceptanceEstimator"]


def step(obj, p, yes):
    obj.features.zero_()
    obj.predictions.fill_(p)
    obj._steps_since_refit = 99
    i = torch.arange(24, device="cuda", dtype=torch.int32)
    a = i * 0 + yes
    obj.step(i, a + 1, 5 - a)
    assert obj.counts.count_nonzero() == 0
    return obj.intercepts.cpu().tolist()


a = E(32, 5, torch.device("cuda"))
a._trust_enabled = False
b = E(32, 5, torch.device("cuda"))
assert step(a, 0.6, 0) == step(b, 0.6, 0)
for obj in (a, b):
    obj.intercepts.fill_(-15.0)
u, v = step(a, 1.0e-6, 5), step(b, 1.0e-6, 5)
assert min(u) > 1000 and max(v) == -12.5
w = step(b, 0.7, 2)
assert w[0] > v[0] and w[2] < v[2] and w[3:] == v[3:]
print("matched normal; near singular intercept", u[0], v[0], "recovered", w)
for _ in range(64):
    step(b, 1.0e-6, 5)
assert b.intercepts.abs().max() <= 40
print("bounded repeated outliers; masked positions unchanged")
