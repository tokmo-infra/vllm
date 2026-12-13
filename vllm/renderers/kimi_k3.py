# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import cached_property
from typing import Any, cast

from transformers import PreTrainedTokenizerBase

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.tokenizers.kimi_k3_cache import attach_cache
from vllm.tokenizers.kimi_partial import (
    K31_PARTIAL_HEALING_KEY,
    needs_partial_space_healing,
    partial_space_healing_enabled,
    split_partial_space_prefix,
)
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

# Keep the original image mode (including the alpha channel) for K3 instead of
# flattening images onto a background color. Server-level (--media-io-kwargs)
# and request-level media_io_kwargs still take precedence over this default.
_K3_MEDIA_IO_DEFAULTS: dict[str, dict[str, Any]] = {"image": {"image_mode": None}}
_K3_THINKING_EFFORTS = ("low", "high", "max")
_K31_THINKING_EFFORTS = ("low", "medium", "high", "max")


def _merge_k3_media_io_kwargs(
    media_io_kwargs: dict[str, dict[str, Any]] | None,
    video_defaults: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]] | None:
    defaults = _K3_MEDIA_IO_DEFAULTS
    if video_defaults:
        defaults = {**defaults, "video": video_defaults}
    merged = merge_media_io_kwargs(defaults, media_io_kwargs)
    if merged and video_defaults:
        # The frame plan must use the checkpoint config, not a request's.
        merged["video"] = {
            **merged["video"],
            "media_proc_cfg": video_defaults["media_proc_cfg"],
        }
    return merged


def _dump_k3_template_value(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", exclude_none=True)

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()

    return value


def _apply_k3_thinking_kwargs(
    kwargs: dict[str, Any], thinking_efforts: tuple[str, ...]
) -> None:
    if (enable_thinking := kwargs.pop("enable_thinking", None)) is not None:
        kwargs.setdefault("thinking", enable_thinking)

    reasoning_effort = kwargs.pop("reasoning_effort", None)
    if reasoning_effort == "none":
        kwargs.setdefault("thinking", False)
    elif reasoning_effort is not None:
        kwargs.setdefault("thinking_effort", reasoning_effort)

    thinking_effort = kwargs.get("thinking_effort")
    if thinking_effort is not None and thinking_effort not in thinking_efforts:
        supported = ", ".join(thinking_efforts)
        raise VLLMValidationError(
            f"This model supports thinking_effort values: {supported}",
            parameter="thinking_effort",
            value=thinking_effort,
        )


def _normalize_k3_tool_messages(
    conversation: list[ConversationMessage],
    *,
    strict_tool_ids: bool = False,
) -> list[dict[str, Any]]:
    """Reorder tool-result messages to match assistant tool_call order.

    Supports matching by `tool_call_id` or by the synthetic
    `"{tool}:{zero_based_index}"` alias. When any tool message in a
    block cannot be resolved, the whole block is left in its original
    order (graceful fallback).

    Returns a new list; caller-owned message dicts are not mutated.
    """
    normalized: list[dict[str, Any]] = []
    i = 0

    while i < len(conversation):
        message = conversation[i]
        if strict_tool_ids and message.get("role") == "tool":
            raise VLLMValidationError(
                "Tool result has no preceding tool call", parameter="tool_call_id"
            )
        normalized.append(dict(message))
        i += 1

        if message.get("role") != "assistant":
            continue

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            continue

        # Build the lookup table from the assistant's tool_calls.
        targets_by_id: dict[str, tuple[int, str]] = {}
        for position, tool_call in enumerate(tool_calls):
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue

            call_target = (position, name)
            aliases = [f"{name}:{position}"]
            if tool_call_id := tool_call.get("id"):
                aliases = (
                    [str(tool_call_id)]
                    if strict_tool_ids
                    else [str(tool_call_id), *aliases]
                )
            for alias in aliases:
                if strict_tool_ids and alias in targets_by_id:
                    raise VLLMValidationError(
                        "Duplicate assistant tool call ID", parameter="tool_call_id"
                    )
                targets_by_id.setdefault(alias, call_target)

        # Collect consecutive tool messages.
        block_start = i
        while i < len(conversation) and conversation[i].get("role") == "tool":
            i += 1
        if i == block_start:
            if strict_tool_ids:
                raise VLLMValidationError(
                    "Every assistant tool call requires a tool result",
                    parameter="tool_call_id",
                )
            continue

        # Try to resolve every tool message in the block.
        resolved: list[tuple[int, int, dict[str, Any]]] = []
        matched: set[int] = set()
        for order, tool_message in enumerate(conversation[block_start:i]):
            tool_call_id = tool_message.get("tool_call_id")
            resolved_target = (
                targets_by_id.get(str(tool_call_id))
                if tool_call_id is not None
                else None
            )
            if strict_tool_ids and (
                resolved_target is None or resolved_target[0] in matched
            ):
                raise VLLMValidationError(
                    "Unknown or duplicate tool result ID", parameter="tool_call_id"
                )
            if resolved_target is None:
                normalized.extend(dict(item) for item in conversation[block_start:i])
                break

            position, name = resolved_target
            matched.add(position)
            enriched = dict(tool_message)
            enriched["tool"] = name
            enriched["index"] = position + 1
            resolved.append((position, order, enriched))
        else:
            if strict_tool_ids and len(matched) != len(tool_calls):
                raise VLLMValidationError(
                    "Every assistant tool call requires a tool result",
                    parameter="tool_call_id",
                )
            resolved.sort(key=lambda item: (item[0], item[1]))
            normalized.extend(item for _, _, item in resolved)

    return normalized


def _apply_k31_partial_template(
    tokenizer, conversation, kwargs, *, heal_space: str | bool = False
) -> list[int]:
    """Keep the native assistant prefix open, with user text encoded ordinarily."""
    if not conversation or conversation[-1].get("role") != "assistant":
        raise VLLMValidationError(
            "Partial mode requires a final assistant message", parameter="messages"
        )
    final = conversation[-1]
    if not isinstance(final.get("content"), str) or final.get("tool_calls"):
        raise VLLMValidationError(
            "Partial mode requires text content without tool calls",
            parameter="messages",
        )
    history_kwargs = {**kwargs, "add_generation_prompt": False}
    history_kwargs.pop("continue_final_message", None)
    history_ids = tokenizer.apply_chat_template(conversation[:-1], **history_kwargs)
    prefix_ids = tokenizer.apply_chat_template(
        [final],
        tokenize=True,
        add_generation_prompt=False,
        thinking=kwargs.get("thinking", True),
        thinking_effort=None,
    )
    # These are native XTML control segments, not a search through user text.
    suffix = []
    for text, structural in (
        ("<|close|>", True),
        ("response", False),
        ("<|sep|>", True),
        ("<|close|>", True),
        ("message", False),
        ("<|sep|>", True),
        ("<|end_of_msg|>", True),
    ):
        suffix.extend(
            tokenizer._encode_text_piece(text, allow_special_tokens=structural)
        )
    if not suffix or prefix_ids[-len(suffix) :] != suffix:
        raise VLLMValidationError(
            "Tokenizer does not expose the expected Kimi assistant suffix",
            parameter="messages",
        )
    prefix_ids = prefix_ids[: -len(suffix)]
    if heal_space and needs_partial_space_healing(final["content"]):
        retained, replay = split_partial_space_prefix(tokenizer, final["content"])
        original = tokenizer._encode_text_piece(
            final["content"], allow_special_tokens=False
        )
        if prefix_ids[-len(original) :] != original or (
            isinstance(heal_space, str) and heal_space != replay
        ):
            raise VLLMValidationError("K31 partial healing render state mismatch")
        prefix_ids = prefix_ids[: -len(original)] + retained
    return history_ids + prefix_ids


class KimiK3Renderer(BaseRenderer[HfTokenizer]):
    """Render chat prompts with Kimi K3's Python XTML encoding.

    K3 ships no Jinja chat template; its tokenizer renders messages through
    `encoding_k3` instead. We tokenize eagerly so the structural markers keep
    their special-token ids while user- and tool-supplied text stays ordinary.
    """

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)

        self._thinking_efforts = (
            _K31_THINKING_EFFORTS
            if self.model_config.hf_config.model_type == "kimi_k31"
            else _K3_THINKING_EFFORTS
        )
        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _prepare_tokenizer(self, tokenizer: HfTokenizer) -> None:
        attach_cache(self.config, tokenizer)

    @cached_property
    def _video_media_io_defaults(self) -> dict[str, Any] | None:
        if self.mm_processor is None:
            return None
        get_kwargs = getattr(self.mm_processor.info, "get_video_loader_kwargs", None)
        return get_kwargs() if get_kwargs is not None else None

    def _apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        tokenizer_cls: type[PreTrainedTokenizerBase] = type(tokenizer)
        if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
            # The pool overrides apply_chat_template to route calls to its
            # copies; check the class it wraps.
            tokenizer_cls = cast(
                type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0]
            )
        if (
            tokenizer_cls.apply_chat_template
            is PreTrainedTokenizerBase.apply_chat_template
        ):
            raise VLLMValidationError(
                "The kimi_k3 tokenizer mode requires native chat encoding.",
                parameter="tokenizer_mode",
            )

        # Tokenize eagerly: K3 encodes structural markers as special tokens and
        # user/tool text as ordinary tokens, so we cannot defer to a plain
        # re-tokenization of the rendered string downstream.
        kwargs = params.get_apply_chat_template_kwargs()
        heal_space = kwargs.pop(K31_PARTIAL_HEALING_KEY, False)
        if heal_space and not partial_space_healing_enabled(
            getattr(self.model_config, "logits_processors", None)
        ):
            raise VLLMValidationError("K31 partial healing sampler is not enabled")
        _apply_k3_thinking_kwargs(kwargs, self._thinking_efforts)
        if self.model_config.hf_config.model_type == "kimi_k31":
            kwargs.setdefault("thinking_effort", "max")
        if params.tool_choice not in (None, "auto"):
            kwargs["tool_choice"] = _dump_k3_template_value(params.tool_choice)
        if params.response_format is not None:
            kwargs["response_format"] = _dump_k3_template_value(params.response_format)
        kwargs["tokenize"] = True
        if self.model_config.hf_config.model_type == "kimi_k31" and kwargs.get(
            "continue_final_message"
        ):
            return _apply_k31_partial_template(
                tokenizer,
                conversation,
                kwargs,
                heal_space=heal_space,
            )
        return tokenizer.apply_chat_template(conversation, **kwargs)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=_merge_k3_media_io_kwargs(
                params.media_io_kwargs, self._video_media_io_defaults
            ),
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        rendered_conversation = _normalize_k3_tool_messages(
            conversation,
            strict_tool_ids=self.model_config.hf_config.model_type == "kimi_k31",
        )
        prompt = parse_dec_only_prompt(
            self._apply_chat_template(rendered_conversation, params)
        )
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return cast(list[ConversationMessage], rendered_conversation), prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=_merge_k3_media_io_kwargs(
                params.media_io_kwargs, self._video_media_io_defaults
            ),
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        rendered_conversation = _normalize_k3_tool_messages(
            conversation,
            strict_tool_ids=self.model_config.hf_config.model_type == "kimi_k31",
        )
        token_ids = await self._apply_chat_template_async(rendered_conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return cast(list[ConversationMessage], rendered_conversation), prompt
