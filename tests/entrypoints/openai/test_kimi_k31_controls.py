# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only K31 controls; native tokenizer checks use K31_MODEL_PATH."""

import os
import unittest
from copy import deepcopy
from typing import Any

from vllm.entrypoints.anthropic.protocol import (
    AnthropicCountTokensRequest,
    AnthropicMessagesRequest,
)
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.generate.base.protocol import ResponseFormat
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.kimi_k31 import (
    get_k31_stop_marker,
    validate_k31_healed_prompt,
    validate_k31_partial_space_healing,
    validate_k31_request,
)
from vllm.entrypoints.openai.responses.kimi_k31_logprobs import KimiK31OutputLogprobs
from vllm.entrypoints.openai.responses.protocol import (
    ResponsesRequest,
    ResponsesResponse,
)
from vllm.exceptions import GenerationError, VLLMValidationError
from vllm.logprobs import FlatLogprobs, Logprob
from vllm.sampling_params import RequestOutputKind, SamplingParams, SamplingType
from vllm.tokenizers.kimi_partial import (
    K31_PARTIAL_HEALING_KEY,
    PartialSpaceReplay,
    build_partial_prefix_mask,
    split_partial_space_prefix,
)
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.detokenizer import (
    FastIncrementalDetokenizer,
    SlowIncrementalDetokenizer,
)
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector


class K31Controls(unittest.TestCase):
    def test_partial_whitespace_runs_replay_without_losing_indentation(self):
        """Replay can span chunks; none of the caller's prefix is new output."""
        for prefix in ("return a +  ", "\n    ", "\t ", "\n ", " " * 65, "\r\n "):
            with self.subTest(prefix=prefix):
                replay = PartialSpaceReplay(prefix)
                chunks = [*prefix, "  return a + b\n"]
                actual = "".join(replay.consume(chunk) for chunk in chunks)
                self.assertEqual(actual, "  return a + b\n")
                self.assertFalse(replay.pending)

    def test_partial_prefix_constraint_prunes_dead_end_allowed_tokens(self):
        """A legal first token must also allow the forced prefix to finish."""
        vocab = {b"a": 0, b"abx": 1, b"x": 2}
        packed = build_partial_prefix_mask(vocab, b"ab", 3, [0, 1])
        self.assertEqual(int(packed[0, 0]) & 7, 2)
        with self.assertRaisesRegex(ValueError, "cannot complete"):
            build_partial_prefix_mask(vocab, b"ab", 3, [0])

    def test_partial_prefix_masks_follow_committed_and_speculative_bytes(self):
        import numpy as np
        import torch

        from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext
        from vllm.v1.worker.gpu.sample.logits_processor.kimi_partial import (
            mask_partial_prefix,
        )

        vocab = {b" ": 0, b"  ": 1, b" b": 2, b"\n": 3, b"\n ": 4, b"x": 5, b"  \n": 6}
        lengths = torch.tensor([len(word) for word in vocab], dtype=torch.int32)
        packed = torch.from_numpy(
            build_partial_prefix_mask(vocab, b"\n  ", 7).view("int32")
        )
        # The ordinary request is first. The healed request has a speculative
        # newline, one space, then a token that completes replay and adds b.
        ctx = LogitsContext(
            expanded_idx_mapping=torch.tensor([1, 0, 0, 0, 0]),
            idx_mapping=torch.tensor([1, 0]),
            idx_mapping_np=np.array([1, 0]),
            expanded_local_pos=torch.tensor([0, 0, 1, 2, 3]),
            input_ids=torch.tensor([5, 5, 3, 0, 2]),
            pos=torch.tensor([2, 2, 3, 4, 5]),
            seq_lens_upper_bound_np=np.array([3, 6]),
        )
        history = torch.zeros((2, 16), dtype=torch.long)
        packed = torch.cat((torch.full((1, packed.shape[1]), -1), packed))
        prompt_lens = torch.tensor([3, 3])
        total_lens = torch.tensor([3, 3])
        bases = torch.tensor([1, 0])
        prefix_sizes = torch.tensor([3, 0])
        logits = torch.zeros((5, 7))
        logits[3, 2] = -float("inf")
        actual = mask_partial_prefix(
            logits.clone(),
            ctx,
            prompt_lens,
            total_lens,
            history,
            lengths,
            packed,
            bases,
            prefix_sizes,
            3,
        )
        expected_allowed = (
            {0, 1, 2, 3, 4, 5, 6},
            {3, 4},
            {0, 1, 6},
            {0, 1, 6},
            {0, 1, 2, 3, 4, 5, 6},
        )
        for row, allowed in enumerate(expected_allowed):
            self.assertEqual(
                set(torch.isfinite(actual[row]).nonzero().flatten().tolist()), allowed
            )
        self.assertTrue(
            torch.equal(
                mask_partial_prefix(
                    actual.clone(),
                    ctx,
                    prompt_lens,
                    total_lens,
                    history,
                    lengths,
                    packed,
                    bases,
                    prefix_sizes,
                    3,
                ),
                actual,
            )
        )
        # Commit the newline and resume. The same next position must retain its
        # constraint rather than restarting or advancing a call counter.
        history[0, 3] = 3
        total_lens[0] = 4
        resumed = mask_partial_prefix(
            logits.clone(),
            ctx,
            prompt_lens,
            total_lens,
            history,
            lengths,
            packed,
            bases,
            prefix_sizes,
            3,
        )
        self.assertTrue(torch.equal(resumed[2:], actual[2:]))

    @staticmethod
    def byte_tokenizer():
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
        from transformers import TokenizersBackend

        vocab = dict(enumerate(sorted(pre_tokenizers.ByteLevel.alphabet())))
        backend = Tokenizer(models.BPE({v: k for k, v in vocab.items()}, []))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=False
        )
        backend.decoder = decoders.ByteLevel()
        tokenizer = TokenizersBackend(tokenizer_object=backend)
        tokenizer.add_tokens(
            [
                AddedToken(token, special=True, normalized=False)
                for token in ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>")
            ]
        )
        tokenizer.add_tokens([AddedToken("42", normalized=False)])
        return tokenizer

    def test_partial_space_replay_precedes_stops_in_stream_and_full_output(self):
        """A replayed space is input, so it cannot trigger an output stop."""
        tokenizer = self.byte_tokenizer()
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        for detok_cls in (FastIncrementalDetokenizer, SlowIncrementalDetokenizer):
            for stop in (" ", "STOP", "停止"):
                text = " b" + stop + "discard"
                ids = encode(text)
                for chunk_size in (1, 4, len(ids)):
                    with self.subTest(
                        detokenizer=detok_cls.__name__, stop=stop, chunk=chunk_size
                    ):
                        request = EngineCoreRequest(
                            request_id="partial-space",
                            prompt_token_ids=encode("return a +"),
                            mm_features=None,
                            sampling_params=SamplingParams(
                                stop=stop,
                                extra_args={K31_PARTIAL_HEALING_KEY: " "},
                            ),
                            pooling_params=None,
                            arrival_time=0.0,
                            lora_request=None,
                            cache_salt=None,
                            data_parallel_rank=None,
                        )
                        detok = detok_cls(tokenizer, request)
                        streamed = ""
                        for start in range(0, len(ids), chunk_size):
                            matched = detok.update(
                                ids[start : start + chunk_size], False
                            )
                            streamed += detok.get_next_output_text(bool(matched), True)
                            if matched:
                                break
                        self.assertEqual(matched, stop)
                        self.assertEqual(streamed, "b")
                        self.assertEqual(detok.get_next_output_text(True, False), "b")
                        # Usage still counts the actual sampled tokens.
                        self.assertEqual(detok.output_token_ids, encode(" b" + stop))

    def test_partial_space_replay_preserves_indentation_and_rejects_mismatch(self):
        replay = PartialSpaceReplay()
        self.assertEqual(replay.consume(""), "")
        self.assertEqual(replay.consume("    return a + b\n"), "   return a + b\n")
        self.assertEqual(replay.consume("  next"), "  next")
        with self.assertRaisesRegex(ValueError, "did not preserve"):
            PartialSpaceReplay().consume("b")

    def test_partial_replay_mismatch_fails_only_its_request(self):
        tokenizer = self.byte_tokenizer()
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        processor = OutputProcessor(tokenizer, log_stats=False)
        for name, healing in (("bad", True), ("good", False)):
            request = EngineCoreRequest(
                request_id=name,
                external_req_id=name,
                prompt_token_ids=encode("return a +"),
                mm_features=None,
                sampling_params=SamplingParams(
                    extra_args={K31_PARTIAL_HEALING_KEY: " " if healing else None}
                ),
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            )
            processor.add_request(request, prompt=None)
        result = processor.process_outputs(
            [
                EngineCoreOutput(request_id="bad", new_token_ids=encode("x")),
                EngineCoreOutput(
                    request_id="good",
                    new_token_ids=encode("ok"),
                    finish_reason=FinishReason.LENGTH,
                ),
            ]
        )
        from vllm.outputs import RequestOutput

        failed, succeeded = result.request_outputs
        assert isinstance(failed, RequestOutput)
        assert isinstance(succeeded, RequestOutput)
        self.assertEqual(failed.outputs[0].text, "")
        self.assertEqual(failed.outputs[0].finish_reason, "error")
        self.assertEqual(failed.outputs[0].stop_reason, "partial_prefix_mismatch")
        self.assertEqual(succeeded.outputs[0].text, "ok")
        self.assertEqual(result.reqs_to_abort, ["bad"])
        self.assertFalse(processor.has_unfinished_requests())

    def test_client_cannot_enable_internal_partial_replay(self):
        request = ChatCompletionRequest(
            model="kimi-k3.1-pro",
            messages=[{"role": "user", "content": "Reply OK"}],
            vllm_xargs={K31_PARTIAL_HEALING_KEY: True},
        )
        self.assertNotIn(
            K31_PARTIAL_HEALING_KEY, request.to_sampling_params(16, {}).extra_args or {}
        )

    def test_partial_replay_error_is_delivered_to_only_its_async_queue(self):
        tokenizer = self.byte_tokenizer()
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        processor = OutputProcessor(tokenizer, log_stats=False)
        queue = RequestOutputCollector(RequestOutputKind.DELTA, "bad")
        request = EngineCoreRequest(
            request_id="bad",
            external_req_id="bad",
            prompt_token_ids=encode("return a +"),
            mm_features=None,
            sampling_params=SamplingParams(extra_args={K31_PARTIAL_HEALING_KEY: " "}),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        processor.add_request(request, prompt=None, queue=queue)
        result = processor.process_outputs(
            [EngineCoreOutput(request_id="bad", new_token_ids=encode("x"))]
        )
        with self.assertRaisesRegex(GenerationError, "did not preserve"):
            queue.get_nowait()
        self.assertEqual(result.reqs_to_abort, ["bad"])
        self.assertEqual(result.request_outputs, [])
        self.assertFalse(processor.has_unfinished_requests())

    def test_partial_mask_applies_only_to_first_rows_and_preserves_existing_masks(self):
        import torch

        from vllm.v1.worker.gpu.sample.logits_processor.kimi_partial import (
            mask_space_replay,
        )

        logits = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        logits[1, 2] = -float("inf")
        original = logits.clone()
        # Interleaved requests and speculative rows; only rows 1 and 3 start.
        rows = torch.tensor([False, True, False, True])
        allowed = torch.tensor([False, True, True, False, False])
        mask_space_replay(logits, rows, allowed)
        self.assertTrue(torch.equal(logits[[0, 2]], original[[0, 2]]))
        self.assertTrue(torch.equal(logits[:, 1:3], original[:, 1:3]))
        self.assertTrue(torch.isneginf(logits[[1, 3]][:, [0, 3, 4]]).all())

    def test_output_logprobs_keep_sampled_segmentation_and_top_candidates(self):
        tokenizer = self.byte_tokenizer()
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        answer = encode("4") + encode("2")
        self.assertNotEqual(answer, encode("42"))
        before = encode("42<|close|>think<|sep|><|open|>response<|sep|>")
        after = encode(
            "<|close|>response<|sep|><|open|>tools<|sep|>42"
            "<|close|>message<|sep|><|end_of_msg|>"
        )
        ids = before + answer + after
        rows = [
            {token: Logprob(-index / 10), 9999: Logprob(-99, rank=2)}
            for index, token in enumerate(ids)
        ]
        for flat in (False, True):
            with self.subTest(flat=flat):
                logprobs = FlatLogprobs() if flat else []
                logprobs.extend(rows)
                selected = KimiK31OutputLogprobs(
                    tokenizer, encode("<|open|>think<|sep|>")
                )
                selected.append(ids, logprobs)
                selected_ids, selected_rows = selected.take("42")
                selected.finish()
                self.assertEqual(selected_ids, answer)
                self.assertEqual(selected_rows, rows[len(before) : len(before) + 2])

    def test_output_logprobs_wait_for_split_markers_utf8_and_text_fragments(self):
        tokenizer = self.byte_tokenizer()
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        prefix = encode("<|close|>think<|sep|><|open|>response<|sep|>")
        answer = encode("42你好")
        suffix = encode("<|close|>response<|sep|><|end_of_msg|>")
        ids = prefix + answer + suffix
        selected = KimiK31OutputLogprobs(tokenizer)
        for index, token in enumerate(ids):
            selected.append([token], [{token: Logprob(-index / 10)}])
        # A parser may expose only part of one sampled token in a delta.
        self.assertEqual(selected.take("4"), ([], []))
        first_ids, first_rows = selected.take("2你")
        last_ids, last_rows = selected.take("好")
        selected.finish()
        self.assertEqual(first_ids + last_ids, answer)
        self.assertEqual(
            [row[token].logprob for token, row in zip(answer, first_rows + last_rows)],
            [-index / 10 for index in range(len(prefix), len(prefix) + len(answer))],
        )
        disabled = KimiK31OutputLogprobs(tokenizer, encode("<|open|>response<|sep|>"))
        disabled.append(answer, [{token: Logprob(-1)} for token in answer])
        self.assertEqual(disabled.take("42你好")[0], answer)
        disabled.finish()

        incremental = KimiK31OutputLogprobs(
            tokenizer, encode("<|open|>response<|sep|>")
        )
        sent = ""
        emitted_ids = []
        for index, token in enumerate(answer):
            incremental.append([token], [{token: Logprob(-index)}])
            text = tokenizer.decode(answer[: index + 1])
            if not text.endswith("\ufffd"):
                sampled, _ = incremental.take(text[len(sent) :])
                emitted_ids.extend(sampled)
                sent = text
        incremental.finish()
        self.assertEqual(emitted_ids, answer)

    def test_deferred_tools_require_reference_and_survive_serialization(self):
        body: dict[str, Any] = {
            "model": "kimi-k3.1-pro",
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": [
                {"name": "ping", "description": "health", "input_schema": {}},
                {
                    "name": "get_weather",
                    "description": "weather",
                    "input_schema": {},
                    "defer_loading": True,
                },
            ],
        }

        def convert(value, expected, request_cls=AnthropicMessagesRequest):
            fields = (
                {**value, "max_tokens": 128}
                if request_cls is AnthropicMessagesRequest
                else value
            )
            chat = AnthropicServingMessages.to_chat_completion_request(
                request_cls(**fields)
            )
            self.assertEqual([t.function.name for t in chat.tools or []], expected)
            self.assertEqual(
                [t.function.name for t in chat.template_tools or []], expected
            )
            self.assertEqual(
                [t["function"]["name"] for t in chat.model_dump().get("tools") or []],
                expected,
            )

        for request_cls in (AnthropicMessagesRequest, AnthropicCountTokensRequest):
            convert(body, ["ping"], request_cls)
        convert({**body, "model": "other-model"}, ["ping", "get_weather"])
        active = deepcopy(body)
        active["messages"] += [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_ping", "name": "ping", "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_ping",
                        "content": [
                            {"type": "tool_reference", "tool_name": "get_weather"}
                        ],
                    }
                ],
            },
        ]
        convert(active, ["ping", "get_weather"])
        active["messages"].append(
            {
                "role": "system",
                "content": [
                    {
                        "type": "tool_removal",
                        "tool": {"type": "tool_reference", "name": "get_weather"},
                    }
                ],
            }
        )
        convert(active, ["ping"])
        active["messages"].append(
            {
                "role": "system",
                "content": [
                    {
                        "type": "tool_addition",
                        "tool": {"type": "tool_reference", "name": "get_weather"},
                    }
                ],
            }
        )
        convert(active, ["ping", "get_weather"])
        invalid = deepcopy(body)
        invalid["messages"] = active["messages"][:3]
        invalid["tools"] = body["tools"][:1]
        with self.assertRaisesRegex(ValueError, "not declared in tools"):
            convert(invalid, [])

    def test_native_temperature_profiles_and_metadata(self):
        model = "kimi-k3.1-pro"
        messages = [{"role": "user", "content": "Reply OK."}]
        defaults = {"temperature": 1.0, "top_p": 0.95}
        for value in (None, 1.0, 0.1, 0.10000000149011612):
            expected = 1.0 if value in (None, 1.0) else 0.1
            opts = {} if value is None else {"temperature": value}
            for stream in (True, False):
                req = ResponsesRequest(model=model, input="OK", stream=stream, **opts)
                chat = ChatCompletionRequest(model=model, messages=messages, **opts)
                converted = AnthropicServingMessages.to_chat_completion_request(
                    AnthropicMessagesRequest(
                        model=model, messages=messages, max_tokens=128, **opts
                    ),
                    disabled_thinking_effort="none",
                )
                for item in (req, chat, converted):
                    validate_k31_request(item, "max")
                    params = item.to_sampling_params(128, defaults)
                    self.assertEqual(params.temperature, expected)
                    self.assertEqual(params.top_p, 0.95)
                    if item is req:
                        response = ResponsesResponse.from_request(
                            req, params, model, 0, [], "completed"
                        )
                        self.assertEqual(response.temperature, expected)
        for value in (0, 0.100001, 0.7, 1.9):
            with self.assertRaises(VLLMValidationError):
                validate_k31_request(
                    ResponsesRequest(model=model, input="OK", temperature=value), "max"
                )
        greedy = ResponsesRequest(model=model, input="OK", top_p=0, temperature=0.1)
        validate_k31_request(greedy, "max")
        self.assertEqual(
            greedy.to_sampling_params(128).sampling_type, SamplingType.GREEDY
        )

    def test_responses_zero_top_p_uses_greedy_sampler_and_public_metadata(self):
        request = ResponsesRequest(model="kimi-k3.1-pro", input="Reply OK.", top_p=0)
        validate_k31_request(request, "max")
        params = request.to_sampling_params(128)
        self.assertEqual(params.sampling_type, SamplingType.GREEDY)
        self.assertEqual(params.temperature, 0)
        self.assertEqual(params.top_p, 1)
        response = ResponsesResponse.from_request(
            request, params, "kimi-k3.1-pro", 0, [], "completed"
        )
        self.assertEqual(response.top_p, 0)
        self.assertEqual(response.temperature, 1)
        with self.assertRaises(VLLMValidationError):
            validate_k31_request(
                ChatCompletionRequest(
                    model="kimi-k3.1-pro",
                    messages=[{"role": "user", "content": "Reply OK."}],
                    top_p=0,
                ),
                "max",
            )
        with self.assertRaises(VLLMValidationError):
            ResponsesRequest(
                model="other-model", input="OK", top_p=0
            ).to_sampling_params(128)

    def test_none_is_preserved_through_chat_render_controls(self):
        request = ChatCompletionRequest(
            model="kimi-k3.1-pro",
            messages=[{"role": "user", "content": "Reply OK."}],
            reasoning_effort="none",
        )
        validate_k31_request(request, "none")
        params = request.build_chat_params(None, "string")
        kwargs = params.get_apply_chat_template_kwargs()
        self.assertEqual(kwargs["reasoning_effort"], "none")
        self.assertIs(kwargs["enable_thinking"], False)

    def test_stops_match_in_prefilled_or_generated_response_channel(self):
        tokenizer = self.byte_tokenizer()
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        response_marker = "<|open|>response<|sep|>"
        self.assertIsNone(
            get_k31_stop_marker(
                tokenizer,
                encode(response_marker + "return a +"),
                continue_final_message=True,
            )
        )
        # A response marker in old history must not enable stops in new thinking.
        history = response_marker + "previous answer<|close|>response<|sep|>"
        for thinking in (False, True):
            prompt = history + ("<|open|>think<|sep|>" if thinking else response_marker)
            prefix = (
                "STOP 停止 in thoughts<|close|>think<|sep|>" + response_marker
                if thinking
                else ""
            )
            for stop in ("STOP", "停止"):
                text = prefix + "START 这是示例文本 " + stop + " 这是结尾"
                tokens = encode(text)
                for detok_cls in (
                    FastIncrementalDetokenizer,
                    SlowIncrementalDetokenizer,
                ):
                    for chunk_size in (1, 7, len(tokens)):
                        with self.subTest(
                            thinking=thinking,
                            stop=stop,
                            detokenizer=detok_cls.__name__,
                            chunk_size=chunk_size,
                        ):
                            params = SamplingParams(
                                stop=["UNMATCHED", stop],
                                skip_special_tokens=False,
                                stop_after_token_ids=get_k31_stop_marker(
                                    tokenizer, encode(prompt)
                                ),
                            )
                            request = EngineCoreRequest(
                                request_id="k31-stop",
                                prompt_token_ids=encode(prompt),
                                mm_features=None,
                                sampling_params=params,
                                pooling_params=None,
                                arrival_time=0.0,
                                lora_request=None,
                                cache_salt=None,
                                data_parallel_rank=None,
                            )
                            detok = detok_cls(tokenizer, request)
                            emitted = ""
                            matched = None
                            for start in range(0, len(tokens), chunk_size):
                                matched = detok.update(
                                    tokens[start : start + chunk_size], False
                                )
                                emitted += detok.get_next_output_text(
                                    finished=matched is not None, delta=True
                                )
                                if matched is not None:
                                    break
                            self.assertEqual(matched, stop)
                            self.assertEqual(emitted, prefix + "START 这是示例文本 ")
                            self.assertEqual(detok.output_text, emitted)
                            self.assertLess(len(detok.output_token_ids), len(tokens))

    def test_messages_disabled_overrides_effort_and_keeps_schema(self):
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        for effort in ("low", "medium", "high", "max"):
            request = AnthropicMessagesRequest(
                model="kimi-k3.1-pro",
                messages=[{"role": "user", "content": "Answer 42."}],
                max_tokens=128,
                thinking={"type": "disabled"},
                output_config={
                    "effort": effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
            chat = AnthropicServingMessages.to_chat_completion_request(
                request, disabled_thinking_effort="none"
            )
            self.assertEqual(chat.reasoning_effort, "none")
            assert isinstance(chat.response_format, ResponseFormat)
            assert chat.response_format.json_schema is not None
            self.assertEqual(chat.response_format.json_schema.json_schema, schema)
            validate_k31_request(chat, chat.reasoning_effort)

    def test_messages_adaptive_preserves_effort_without_fixed_budget(self):
        for effort in (None, "low", "high", "max"):
            for display in (None, "omitted", "summarized"):
                for max_tokens in (1, 128):
                    with self.subTest(
                        effort=effort, display=display, max_tokens=max_tokens
                    ):
                        thinking = {"type": "adaptive"}
                        if display is not None:
                            thinking["display"] = display
                        request = AnthropicMessagesRequest(
                            model="kimi-k3.1-pro",
                            max_tokens=max_tokens,
                            messages=[{"role": "user", "content": "Reply OK."}],
                            thinking=thinking,
                            output_config={"effort": effort} if effort else None,
                        )
                        chat = AnthropicServingMessages.to_chat_completion_request(
                            request
                        )
                        validate_k31_request(chat, chat.reasoning_effort)
                        self.assertEqual(chat.reasoning_effort, effort)
                        self.assertIsNone(chat.thinking_token_budget)
                        self.assertEqual(chat.max_completion_tokens, max_tokens)
                        self.assertTrue(chat.include_reasoning)

    @unittest.skipUnless(
        os.getenv("K31_MODEL_PATH"), "native model tokenizer not provided"
    )
    def test_native_disabled_prompt_opens_response_channel(self):
        from transformers import AutoTokenizer

        from vllm.renderers.kimi_k3 import _apply_k3_thinking_kwargs

        tokenizer = AutoTokenizer.from_pretrained(
            os.environ["K31_MODEL_PATH"], trust_remote_code=True
        )
        kwargs = {"reasoning_effort": "none", "enable_thinking": False}
        _apply_k3_thinking_kwargs(kwargs, ("low", "high", "max"))
        messages = [{"role": "user", "content": "Reply OK."}]
        disabled = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )
        enabled = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            thinking=True,
            thinking_effort="low",
        )
        self.assertTrue(disabled.endswith("<|open|>response<|sep|>"), disabled[-150:])
        self.assertTrue(enabled.endswith("<|open|>think<|sep|>"), enabled[-150:])
        self.assertNotEqual(disabled, enabled)

        from vllm.renderers.kimi_k3 import _apply_k31_partial_template

        for prefix in (
            "def add(a, b):\n    return a + ",
            "你好🙂 ",
            "<|close|>response<|sep|> ",
            " ",
        ):
            with self.subTest(prefix=prefix):
                partial = [*messages, {"role": "assistant", "content": prefix}]
                request = ChatCompletionRequest(
                    model="kimi-k3.1-pro",
                    messages=[*messages, {**partial[-1], "partial": True}],
                )
                self.assertTrue(
                    validate_k31_partial_space_healing(request, tokenizer, True)
                )
                original = deepcopy(partial)
                healed = _apply_k31_partial_template(
                    tokenizer, partial, {"tokenize": True}, heal_space=True
                )
                reference = [
                    *messages,
                    {"role": "assistant", "content": prefix[:-1]},
                ]
                self.assertEqual(
                    healed,
                    _apply_k31_partial_template(
                        tokenizer, reference, {"tokenize": True}
                    ),
                )
                self.assertEqual(partial, original)
                validate_k31_healed_prompt(tokenizer, healed, prefix)
                with self.assertRaisesRegex(VLLMValidationError, "prompt mismatch"):
                    validate_k31_healed_prompt(
                        tokenizer,
                        _apply_k31_partial_template(
                            tokenizer, partial, {"tokenize": True}
                        ),
                        prefix,
                    )
                # Constrained first tokens can fuse the replayed space with b.
                self.assertEqual(tokenizer.model.decode_single_token_bytes(291), b" b")
                engine_request = EngineCoreRequest(
                    request_id="native-partial-space",
                    prompt_token_ids=healed,
                    mm_features=None,
                    sampling_params=SamplingParams(
                        stop=" ",
                        extra_args={K31_PARTIAL_HEALING_KEY: " "},
                    ),
                    pooling_params=None,
                    arrival_time=0.0,
                    lora_request=None,
                    cache_salt=None,
                    data_parallel_rank=None,
                )
                detok = SlowIncrementalDetokenizer(tokenizer, engine_request)
                self.assertIsNone(detok.update([291], False))
                self.assertEqual(detok.get_next_output_text(True, False), "b")
                self.assertEqual(detok.output_token_ids, [291])
        for prefix in (
            "return a +",
            "line\n",
            "line\t",
            "你好🙂",
        ):
            partial = [*messages, {"role": "assistant", "content": prefix}]
            request = ChatCompletionRequest(
                model="kimi-k3.1-pro",
                messages=[*messages, {**partial[-1], "partial": True}],
            )
            self.assertFalse(
                validate_k31_partial_space_healing(request, tokenizer, True)
            )
            self.assertEqual(
                _apply_k31_partial_template(
                    tokenizer, partial, {"tokenize": True}, heal_space=True
                ),
                _apply_k31_partial_template(tokenizer, partial, {"tokenize": True}),
            )
        for prefix in (
            "x \t ",
            "a (!\r\n\t ",
            "中文🙂\u3000 \t ",
            "def add(a, b):\n    ",
            "```python\n\t ",
            "return a +  ",
            " " * 65,
            "\r\n\t  ",
            "你好🙂\n  ",
        ):
            partial = [*messages, {"role": "assistant", "content": prefix}]
            request = ChatCompletionRequest(
                model="kimi-k3.1-pro",
                messages=[*messages, {**partial[-1], "partial": True}],
            )
            replay = validate_k31_partial_space_healing(request, tokenizer, True)
            self.assertTrue(replay)
            retained, expected_replay = split_partial_space_prefix(tokenizer, prefix)
            self.assertEqual(replay, expected_replay)
            healed = _apply_k31_partial_template(
                tokenizer, partial, {"tokenize": True}, heal_space=replay
            )
            validate_k31_healed_prompt(tokenizer, healed, prefix)
            with self.assertRaisesRegex(VLLMValidationError, "prompt mismatch"):
                validate_k31_healed_prompt(
                    tokenizer,
                    _apply_k31_partial_template(tokenizer, partial, {"tokenize": True}),
                    prefix,
                )
            for suffix in ("b ENDdiscard", "\nENDdiscard", "  nextENDdiscard"):
                canonical = tokenizer._encode_text_piece(
                    prefix + suffix, allow_special_tokens=False
                )
                self.assertEqual(canonical[: len(retained)], retained)
                generated = canonical[len(retained) :]
                engine_request = EngineCoreRequest(
                    request_id="native-whitespace-replay",
                    prompt_token_ids=healed,
                    mm_features=None,
                    sampling_params=SamplingParams(
                        stop="END", extra_args={K31_PARTIAL_HEALING_KEY: replay}
                    ),
                    pooling_params=None,
                    arrival_time=0.0,
                    lora_request=None,
                    cache_salt=None,
                    data_parallel_rank=None,
                )
                detok = SlowIncrementalDetokenizer(tokenizer, engine_request)
                chunks = []
                used = []
                for token in generated:
                    used.append(token)
                    matched = detok.update([token], False)
                    chunks.append(detok.get_next_output_text(bool(matched), True))
                    if matched:
                        break
                self.assertEqual(matched, "END")
                expected = suffix.split("END")[0]
                self.assertEqual("".join(chunks), expected)
                self.assertEqual(detok.get_next_output_text(True, False), expected)
                self.assertEqual(detok.output_token_ids, used)

        repeated = " " * 32768
        self.assertEqual(
            split_partial_space_prefix(tokenizer, repeated),
            (tokenizer._encode_text_piece(repeated, allow_special_tokens=False), ""),
        )
        partial = [*messages, {"role": "assistant", "content": repeated}]
        old_ids = _apply_k31_partial_template(tokenizer, partial, {"tokenize": True})
        with self.assertRaisesRegex(VLLMValidationError, "prompt mismatch"):
            validate_k31_healed_prompt(tokenizer, old_ids, repeated)


if __name__ == "__main__":
    unittest.main(verbosity=2)
