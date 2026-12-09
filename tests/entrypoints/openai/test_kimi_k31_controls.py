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
    validate_k31_request,
)
from vllm.entrypoints.openai.responses.kimi_k31_logprobs import KimiK31OutputLogprobs
from vllm.entrypoints.openai.responses.protocol import (
    ResponsesRequest,
    ResponsesResponse,
)
from vllm.exceptions import VLLMValidationError
from vllm.logprobs import FlatLogprobs, Logprob
from vllm.sampling_params import SamplingParams, SamplingType
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import (
    FastIncrementalDetokenizer,
    SlowIncrementalDetokenizer,
)


class K31Controls(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
