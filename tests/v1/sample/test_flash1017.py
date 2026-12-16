# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.flash1017 import ASSISTANT, CLOSE, OPEN, Canary, for_sampler

ON = [ASSISTANT, OPEN]


class FirstToken(TestCase):
    def test_only_the_first_position_masks_close(self):
        p = SamplingParams(max_tokens=64, stop_token_ids=[7])
        result = for_sampler(ON, p)
        self.assertEqual(result.min_tokens, 1)
        self.assertEqual(result.all_stop_token_ids, {CLOSE})
        self.assertEqual(result.stop_token_ids, [7])
        self.assertEqual((p.min_tokens, p.all_stop_token_ids), (0, {7}))

    def test_preserve_existing_mask(self):
        p = SamplingParams(min_tokens=1, stop_token_ids=[7])
        self.assertEqual(for_sampler(ON, p).all_stop_token_ids, {7, CLOSE})
        self.assertEqual(p.all_stop_token_ids, {7})

    def test_skip_closed_or_incomplete_boundary(self):
        p = SamplingParams()
        for prompt in ([], [OPEN], [*ON, CLOSE], [*ON, 7], [3, OPEN]):
            self.assertIs(for_sampler(prompt, p), p)

    def test_preserve_caller_constraints(self):
        for p in (
            SamplingParams(min_tokens=2),
            SamplingParams(thinking_token_budget=0),
            SamplingParams(allowed_token_ids=[CLOSE]),
            SamplingParams(min_tokens=1, stop_token_ids=list(range(128))),
        ):
            self.assertIs(for_sampler(ON, p), p)

    def test_rollout_and_safe_default(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "bps"
            p = SamplingParams()
            self.assertIs(Canary(path)("x", ON, p), p)
            for value in ("0", "10001", "1.0", "invalid", "-1", "10000   1"):
                path.write_text(value)
                self.assertIs(Canary(path)("x", ON, p), p)
            path.write_text("10000\n")
            choose = Canary(path)
            self.assertEqual(choose("x", ON, p).all_stop_token_ids, {CLOSE})
            self.assertIs(choose("x", [*ON, CLOSE], p), p)
            path.write_text("100")
            a, b = Canary(path), Canary(path)
            cohort = {i for i in range(1000) if a(str(i), ON, p) is not p}
            self.assertTrue(0 < len(cohort) < 30)
            self.assertEqual(
                cohort, {i for i in range(1000) if b(str(i), ON, p) is not p}
            )


if __name__ == "__main__":
    main(verbosity=2)
