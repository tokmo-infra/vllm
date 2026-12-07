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
from vllm.entrypoints.openai.kimi_k31 import validate_k31_request
from vllm.entrypoints.openai.responses.protocol import (
    ResponsesRequest,
    ResponsesResponse,
)
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingType


class K31Controls(unittest.TestCase):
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
