# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TypeVar

from vllm.entrypoints.generate.base.protocol import DeltaMessage, FunctionCall
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseStreamChoice,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

# Used internally
_ToolCallsContainerT = TypeVar(
    "_ToolCallsContainerT",
    ChatCompletionResponseStreamChoice,
    DeltaMessage,
    list[FunctionCall],
)


def maybe_filter_parallel_tool_calls(
    item: _ToolCallsContainerT,
    request: ChatCompletionRequest | ResponsesRequest,
) -> _ToolCallsContainerT:
    """Filter to first tool call only when parallel_tool_calls is explicitly False."""
    if request.parallel_tool_calls is not False:
        return item

    if isinstance(item, list):
        return item[:1]

    delta = item.delta if isinstance(item, ChatCompletionResponseStreamChoice) else item
    if delta.tool_calls:
        delta.tool_calls = [
            tool_call for tool_call in delta.tool_calls if tool_call.index == 0
        ]
    return item


def resolve_finish_reason(
    engine_finish_reason: str | None,
    _request: ChatCompletionRequest | None,
    tool_calls_made: bool,
) -> str:
    """Map the engine finish reason to the OpenAI chat ``finish_reason``.

    ``tool_calls`` is reported only when the choice actually carries tool
    calls and the engine stopped on its own. A length cut stays visible even
    when the caller forced a named tool.
    """
    finish_reason = engine_finish_reason or "stop"
    if tool_calls_made and finish_reason == "stop":
        return "tool_calls"
    return finish_reason
