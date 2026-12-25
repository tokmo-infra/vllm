# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from unittest import TestCase, main
from unittest.mock import patch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.flash1214 import (
    ASSISTANT,
    CLOSE,
    MODEL_ID,
    OPEN,
    enabled,
    for_sampler,
)

ON = [ASSISTANT, OPEN]


class FirstToken(TestCase):
    def test_model_alias_requires_explicit_identity(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(enabled(MODEL_ID, "kv_consumer"))
            self.assertFalse(enabled("/model", "kv_consumer"))
            os.environ["TOKMO_FLASH1214_DECODE_MODEL"] = "other"
            self.assertFalse(enabled("/model", "kv_consumer"))
            os.environ["TOKMO_FLASH1214_DECODE_MODEL"] = MODEL_ID
            self.assertTrue(enabled("/model", "kv_consumer"))
            first = for_sampler(ON, SamplingParams(seed=5, max_tokens=96))
            self.assertEqual(first.min_tokens, 1)
            self.assertEqual(first.all_stop_token_ids, {CLOSE})
            self.assertFalse(enabled("other", "kv_consumer"))
            for role in (None, "kv_producer", "kv_both"):
                self.assertFalse(enabled("/model", role))
                self.assertFalse(enabled(MODEL_ID, role))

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


if __name__ == "__main__":
    main(verbosity=2)
