# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 API parameters shared by the OpenAI-compatible endpoints."""

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ValidationError

from vllm.exceptions import VLLMValidationError

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike

K31_SAMPLING = {"temperature": 1.0, "top_p": 0.95}
K31_DEFAULT_OUTPUT_TOKENS = 131072


def get_k31_stop_marker(
    tokenizer: "TokenizerLike", prompt_token_ids: list[int] | None
) -> list[int] | None:
    """Wait for the response channel only when it is not already open.

    Disabled thinking prefills this marker. Checking the rendered prompt also
    covers template-level thinking controls without interpreting them twice.
    A marker earlier in conversation history must not enable stops in thinking.
    """
    marker = tokenizer.encode("<|open|>response<|sep|>", add_special_tokens=False)
    if prompt_token_ids is not None and prompt_token_ids[-len(marker) :] == marker:
        return None
    return marker


def normalize_k31_chat_request(data: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Build the parser's inventory without moving model-visible declarations."""
    data = deepcopy(data)
    global_tools = data.get("tools")
    if global_tools is None:
        global_tools = []
    if not isinstance(global_tools, list):
        raise VLLMValidationError("tools must be an array", parameter="tools")
    inventory = list(global_tools)
    known = {}
    for tool in global_tools:
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
            known[tool["function"].get("name")] = tool
    messages = data.get("messages")
    if not isinstance(messages, list):
        return data, len(global_tools)
    has_partial = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        field = f"messages.{index}"
        if "partial" in message:
            partial = message["partial"]
            if not isinstance(partial, bool):
                raise VLLMValidationError(
                    "partial must be a boolean", parameter=f"{field}.partial"
                )
            if partial:
                has_partial = True
                if message.get("role") != "assistant" or index != len(messages) - 1:
                    raise VLLMValidationError(
                        "partial is only valid on the final assistant message",
                        parameter=f"{field}.partial",
                    )
                if not isinstance(message.get("content"), str) or message.get(
                    "tool_calls"
                ):
                    raise VLLMValidationError(
                        "partial requires text content without tool calls",
                        parameter=f"{field}.content",
                    )
                data["continue_final_message"] = True
                data["add_generation_prompt"] = False
        if "tools" not in message:
            continue
        definitions = message["tools"]
        if message.get("role") != "system":
            raise VLLMValidationError(
                "Dynamic tools require a system message", parameter=f"{field}.tools"
            )
        if message.get("content") not in (None, ""):
            raise VLLMValidationError(
                "A dynamic tool declaration cannot also contain content",
                parameter=f"{field}.content",
            )
        if not isinstance(definitions, list) or not definitions:
            raise VLLMValidationError(
                "Dynamic tools must be a non-empty array", parameter=f"{field}.tools"
            )
        for offset, tool in enumerate(definitions):
            parameter = f"{field}.tools.{offset}"
            function = tool.get("function") if isinstance(tool, dict) else None
            if (
                not isinstance(function, dict)
                or tool.get("type") != "function"
                or not isinstance(function.get("name"), str)
                or not function["name"]
                or not isinstance(function.get("description"), str)
                or not isinstance(function.get("parameters"), dict)
            ):
                raise VLLMValidationError(
                    "Dynamic tools require a complete function definition "
                    "with name, description and parameters",
                    parameter=parameter,
                )
            name = function["name"]
            if name in known:
                if known[name] != tool:
                    raise VLLMValidationError(
                        "Conflicting definitions for the same tool name",
                        parameter=f"{parameter}.function.name",
                    )
            else:
                inventory.append(tool)
                known[name] = tool
    if has_partial:
        response_format = data.get("response_format") or {}
        if (
            not isinstance(response_format, dict)
            or response_format.get("type", "text") != "text"
            or data.get("structured_outputs")
        ):
            raise VLLMValidationError(
                "Partial continuation with structured output constraints "
                "is not supported",
                parameter="response_format",
            )
        if inventory and data.get("tool_choice", "auto") != "none":
            raise VLLMValidationError(
                "Partial text continuation with tools requires tool_choice='none'",
                parameter="tool_choice",
            )
    data["tools"] = inventory or None
    # Accept client libraries that always send usage options; there are no
    # streaming chunks to configure for a non-streaming request.
    if not data.get("stream"):
        data.pop("stream_options", None)
    return data, len(global_tools)


def is_k31_model_name(name: str | None) -> bool:
    return bool(
        name
        and name.rsplit("/", 1)[-1].lower()
        in (
            "kimi-k3.1-pro",
            "kimi-k3.1-pro-highspeed",
        )
    )


class K31PromptCacheOptions(BaseModel):
    mode: Literal["implicit", "explicit"] = "implicit"
    ttl: Literal["5m", "30m", "1h"] = "5m"

    @classmethod
    def from_request(cls, value: object) -> "K31PromptCacheOptions":
        try:
            return cls.model_validate(value)
        except ValidationError as error:
            raise VLLMValidationError(
                "Invalid value for 'prompt_cache_options'. Expected mode "
                "'implicit' or 'explicit' and ttl '5m', '30m' or '1h'.",
                parameter="prompt_cache_options",
            ) from error

    def to_response(self) -> "K31PromptCacheOptions":
        return self


class K31MessageCacheControl(BaseModel):
    type: Literal["ephemeral"]
    ttl: Literal["5m", "1h"] = "5m"


def uses_k31_greedy_sampling(request: BaseModel) -> bool:
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

    return (
        isinstance(request, ResponsesRequest)
        and is_k31_model_name(request.model)
        and request.top_p == 0
    )


def validate_k31_request(
    request: "ChatCompletionRequest | ResponsesRequest",
    effort: str | None,
) -> None:
    choice = getattr(request, "tool_choice", None)
    if choice is not None and not isinstance(choice, str):
        raise VLLMValidationError(
            "tool_choice 'specified' is incompatible with thinking enabled",
            parameter="tool_choice",
        )
    for name, expected in {
        **K31_SAMPLING,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "n": 1,
    }.items():
        value = getattr(request, name, None)
        if name == "top_p" and uses_k31_greedy_sampling(request):
            continue
        if value is not None and value != expected:
            raise VLLMValidationError(
                f"Kimi K3.1 requires {name}={expected}", parameter=name, value=value
            )
    kwargs = request.chat_template_kwargs or {}
    for name, value in (
        ("reasoning_effort", effort),
        ("reasoning_effort", kwargs.get("reasoning_effort")),
        ("thinking_effort", kwargs.get("thinking_effort")),
    ):
        if (
            value is not None
            and value not in ("low", "high", "max")
            and not (name == "reasoning_effort" and value == "none")
        ):
            raise VLLMValidationError(
                "Kimi K3.1 supports none, low, high and max reasoning effort",
                parameter=name,
                value=value,
            )
    if (request.model_extra or {}).get("thinking") is not None or any(
        name in kwargs and type(kwargs[name]) is not bool
        for name in ("thinking", "enable_thinking")
    ):
        raise VLLMValidationError(
            "Expected boolean template thinking controls", parameter="thinking"
        )
