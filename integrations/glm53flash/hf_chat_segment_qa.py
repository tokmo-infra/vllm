"""Offline pinned tokenizer parity, running the patch's source with boundary doubles.

Usage: python hf_chat_segment_qa.py GLM_TOKENIZER_DIRECTORY
No model loading, server, downloads, or writes. AST extraction avoids platform/GPU
imports; real HF, Jinja, BPE, SegmentCache, validation and async flow are exercised.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import os
import sys
import time
import types
import unittest
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Literal, TypeVar, cast, overload
from unittest.mock import AsyncMock, Mock, patch

import jinja2
import jinja2.ext
import jinja2.meta
import jinja2.sandbox
from transformers import AutoTokenizer
from typing_extensions import override

FIXTURE = Path(sys.argv[1])
del sys.argv[1]
SRC = Path(__file__).resolve().parents[2]


def source(path):
    return (SRC / path).read_text()


def extract(path, names, cls=None):
    tree = ast.parse(source(path))
    body = tree.body
    if cls:
        body = next(
            n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls
        )
    nodes = []
    for n in body:
        name = getattr(n, "name", None)
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
        if name in names:
            nodes.append(n)
    return nodes


def load(path, names, cls=None):
    exec(
        compile(
            ast.Module(extract(path, names, cls), []),
            path,
            "exec",
            flags=inspect.CO_FUTURE_ANNOTATIONS
            if hasattr(inspect, "CO_FUTURE_ANNOTATIONS")
            else __import__("__future__").annotations.compiler_flag,
        ),
        globals(),
    )


# Only the package initializers are stubs; the native cache files are imported.
for package in ("vllm", "vllm.tokenizers"):
    mod = types.ModuleType(package)
    subpath = Path(*package.split("."))
    mod.__path__ = [str(SRC / subpath)]
    sys.modules[package] = mod

from vllm import envs
from vllm.exceptions import VLLMValidationError
from vllm.tokenizers.glm53_native_cache import (
    EXPECTED_TOKENIZER_SHA256,
    make_cache,
    timed_tokenize_async,
)

logger = Mock(wraps=logging.getLogger("candidate-test"))
logger.info_once = Mock()
TextPrompt = TokensPrompt = EmbedsPrompt = HfTokensPrompt = DictPrompt = dict
merge_media_io_kwargs = lambda *args: None
_T = TypeVar("_T")
P = TypeVar("P")
T = TypeVar("T")

load("vllm/utils/async_utils.py", {"make_async"})
load("vllm/utils/func_utils.py", {"supports_kw", "_supports_kw"})
load(
    "vllm/renderers/params.py",
    {
        "merge_kwargs",
        "recursively_merge_kwargs",
        "TokenizeParams",
        "ChatParams",
        "_PARALLEL_TO_PROMPT_TOKENS",
    },
)
load(
    "vllm/renderers/hf.py",
    {
        "AssistantTracker",
        "_resolve_chat_template_kwargs",
        "_cached_resolve_chat_template_kwargs",
        "_get_hf_base_chat_template_params",
        "resolve_chat_template_kwargs",
        "_template_error_reason",
        "_detect_developer_role_support",
        "_convert_developer_to_system",
        "_consolidate_system_messages",
        "resolve_chat_template",
        "safe_apply_chat_template",
        "_apply_hf_chat_template",
        "_GLM_CHAT_JINJA_KWARGS",
        "_HF_CHAT_SEGMENT_SALT",
        "tokenize_prompt",
    },
)
load("vllm/renderers/inputs/preprocess.py", {"parse_dec_only_prompt"})
load(
    "vllm/renderers/base.py", {"validate_request_chat_template_kwargs"}, "BaseRenderer"
)


def is_list_of(value, typ):
    return all(isinstance(v, typ) for v in value)


# Explicit trusted template: don't invoke AutoProcessor discovery in CPU harness.
get_chat_template_override_path = lambda **kw: None
_get_processor_chat_template = lambda **kw: None


def tokens_input(ids, **kwargs):
    return {"type": "token", "prompt_token_ids": ids, **kwargs}


class BaseBoundary:
    def __init__(self, config, tokenizer):
        self._executor = ThreadPoolExecutor(max_workers=2)
        self.model_config = config.model_config
        self.tokenizer = tokenizer
        self._glm53_native_cache = make_cache(config, tokenizer)
        self._tokenize_text_prompt_async = make_async(
            self._tokenize_text_prompt, self._executor
        )
        if self._glm53_native_cache is not None:
            self._tokenize_prompt_async = timed_tokenize_async(self, self._executor)
        self._async_tokenizer_decode = make_async(tokenizer.decode, self._executor)
        self._process_multimodal_async = AsyncMock(side_effect=self._expand)
        self._get_default_media_io_kwargs = lambda: None

    def get_tokenizer(self):
        return self.tokenizer

    @classmethod
    def __class_getitem__(cls, item):
        return cls

    def _wants_offsets(self, prompt, params):
        return (
            params.return_token_offsets
            and not prompt.get("multi_modal_data")
            and not prompt.get("multi_modal_uuids")
        )

    def _resolve_content_format(self, params):
        return "openai"

    def _apply_prompt_extras(self, prompts, extras):
        for p in prompts:
            p.update(extras)

    def _apply_chat_media_io_kwargs(self, prompts, kwargs):
        pass

    async def tokenize_prompts_async(self, prompts, params):
        return [await self._tokenize_singleton_prompt_async(p, params) for p in prompts]

    async def process_for_engine_async(self, prompt, *_, skip_mm_cache, **__):
        return await self._process_tokens_async(prompt, skip_mm_cache=skip_mm_cache)

    # A position-sensitive processor double, deliberately not the real HF vision model.
    def _expand(self, ids, data, *, mm_uuids, **kwargs):
        img = self.tokenizer.convert_tokens_to_ids("<|image|>")
        positions = [i for i, item in enumerate(ids) if item == img]
        assert len(positions) == len(data["image"])
        expanded = [n for item in ids for n in ([img] * 7 if item == img else [item])]
        return dict(
            type="multimodal",
            prompt_token_ids=expanded,
            positions=positions,
            uuids=mm_uuids,
        )


for method in [
    "_build_tokens_prompt",
    "_apply_prompt_char_offset",
    "_tokenize_text_prompt",
    "_detokenize_prompt_async",
    "_tokenize_singleton_prompt_async",
    "_process_tokens_async",
    "render_chat_async",
]:
    node = extract("vllm/renderers/base.py", {method}, "BaseRenderer")[-1]
    node.decorator_list = [
        d
        for d in node.decorator_list
        if not isinstance(d, ast.Name) or d.id != "track_render"
    ]
    exec(
        compile(
            ast.Module([node], []),
            "base.py",
            "exec",
            flags=__import__("__future__").annotations.compiler_flag,
        ),
        globals(),
    )
    setattr(BaseBoundary, method, globals().pop(method))
BaseRenderer = BaseBoundary
BaseBoundary.validate_request_chat_template_kwargs = globals().pop(
    "validate_request_chat_template_kwargs"
)
load("vllm/renderers/hf.py", {"BaseHfRenderer"})
HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS = frozenset(
    {
        "tokenize",
        "padding",
        "max_length",
        "tokenizer_kwargs",
        "return_dict",
        "return_tensors",
    }
)
HfTokenizer = object
hf_class = extract("vllm/renderers/hf.py", {"HfRenderer"})[0]
hf_class.body = [
    n
    for n in hf_class.body
    if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    or n.name
    in {
        "__init__",
        "_tokenize_prompt",
        "_render_with_timeout",
        "render_messages_async",
    }
]
exec(
    compile(
        ast.Module([hf_class], []),
        "hf.py",
        "exec",
        flags=__import__("__future__").annotations.compiler_flag,
    ),
    globals(),
)


async def fake_parse(messages, *_, **__):
    if messages[-1]["content"] == "bad media":
        raise VLLMValidationError("bad media")
    images = [
        part
        for msg in messages
        if isinstance(msg["content"], list)
        for part in msg["content"]
        if part["type"] == "image"
    ]
    return (
        messages,
        {"image": images} if images else None,
        {"image": ["uuid"] * len(images)} if images else None,
    )


parse_chat_messages_async = AsyncMock(side_effect=fake_parse)


@dataclass
class ChatCompletionRequest:
    cache_salt: str | None = "alpha"
    echo: bool = False
    return_prompt_text: bool = False
    chat_template: str | None = None
    chat_template_kwargs: dict | None = None

    def build_chat_params(self, default_template, given_format, **_):
        return ChatParams(
            chat_template=self.chat_template or default_template,
            chat_template_content_format=given_format,
            chat_template_kwargs=self.chat_template_kwargs or {},
        )


class ResponsesRequest:
    pass


class TokenizeChatRequest:
    pass


is_mistral_tokenizer = lambda tok: False
validate_request_mm_kwargs = lambda **_: None
_reused_prompt_token_ids = lambda *args: None
load("vllm/renderers/online_renderer.py", {"preprocess_chat"}, "OnlineRenderer")


def load_hf_wrappers():
    mod = types.ModuleType("vllm.tokenizers.hf")
    mod.__dict__.update(
        copy=__import__("copy"),
        queue=__import__("queue"),
        contextlib=__import__("contextlib"),
        TokenizersBackend=__import__("transformers").TokenizersBackend,
    )
    names = {
        "ThreadSafeHFTokenizerMixin",
        "get_cached_tokenizer",
        "maybe_make_thread_pool",
    }
    nodes = extract("vllm/tokenizers/hf.py", names)
    exec(
        compile(
            ast.Module(nodes, []),
            "tokenizers/hf.py",
            "exec",
            flags=__import__("__future__").annotations.compiler_flag,
        ),
        mod.__dict__,
    )
    sys.modules[mod.__name__] = mod
    return mod


wrappers = load_hf_wrappers()


class Candidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hashlib

        assert (
            hashlib.sha256((FIXTURE / "tokenizer.json").read_bytes()).hexdigest()
            == EXPECTED_TOKENIZER_SHA256
        )
        cls.tokenizer = wrappers.get_cached_tokenizer(
            AutoTokenizer.from_pretrained(
                FIXTURE,
                local_files_only=True,
                trust_remote_code=False,
            )
        )
        cls.template = (FIXTURE / "chat_template.jinja").read_text()
        cls.config = NS(
            model_config=NS(
                tokenizer=str(FIXTURE),
                hf_config=NS(model_type="glm5_next"),
                enable_prompt_embeds=False,
            ),
            parallel_config=NS(_api_process_rank=0),
        )
        cls.on = cls.renderer(True)
        cls.off = cls.renderer(False)

    @classmethod
    def renderer(cls, enabled, *, shared=False):
        settings = {
            "VLLM_GLM53_TOKENIZER_CACHE_GIB": "0.0625",
            "VLLM_GLM53_TOKENIZER_SHARED_PATH": "",
            "VLLM_GLM53_TOKENIZER_CACHE_EPOCH_FILE": "",
        }
        if enabled:
            settings["VLLM_GLM53_HF_CHAT_SEGMENT_CACHE"] = "shared" if shared else "1"
        with patch.dict(os.environ, settings):
            if not enabled:
                os.environ.pop("VLLM_GLM53_HF_CHAT_SEGMENT_CACHE", None)
            renderer = HfRenderer(cls.config, cls.tokenizer)
        assert renderer._hf_chat_segment_enabled == enabled
        return renderer

    @classmethod
    def tearDownClass(cls):
        for r in (cls.on, cls.off):
            r._executor.shutdown()

    def setUp(self):
        self.cache = self.on._glm53_native_cache.cache
        self.cache.reset()
        self.cache.shared_store = NS(
            get=Mock(side_effect=AssertionError("SQLite read")),
            put=Mock(side_effect=AssertionError("SQLite write")),
        )
        self.settings = TokenizeParams(
            max_total_tokens=250_000, add_special_tokens=False
        )
        self.messages = [{"role": "user", "content": "hello 世界 🙂"}]
        self.tool = [
            {
                "type": "function",
                "function": {"name": "read", "parameters": {"type": "object"}},
            }
        ]

    def chat(
        self,
        renderer=None,
        request=None,
        messages=None,
        settings=None,
        tools=None,
        template=None,
        **kwargs,
    ):
        renderer = renderer or self.on
        request = request or ChatCompletionRequest()
        online = NS(
            renderer=renderer,
            model_config=renderer.model_config,
            reasoning_effort_map=None,
            trust_request_mm_kwargs=False,
        )
        return asyncio.run(
            preprocess_chat(
                online,
                request,
                messages or self.messages,
                template or self.template,
                "openai",
                kwargs or None,
                tools,
                tok_params=settings or self.settings,
            )
        )

    def render_true(self, renderer, messages, salt, **kwargs):
        # tokenize=True is not the ordinary online Chat path at this commit.
        return asyncio.run(
            renderer.render_chat_async(
                [messages],
                ChatParams(
                    chat_template=self.template,
                    _hf_chat_segment_salt=salt,
                    chat_template_kwargs=kwargs,
                ),
                self.settings,
                prompt_extras={"cache_salt": salt},
            )
        )

    def test_boolean_thinking_preserves_ids_and_reuses_segments(self):
        messages = [{"role": "user", "content": "修复函数 / cache " * 4096}]
        for value in (True, False):
            request = ChatCompletionRequest(
                chat_template_kwargs={"thinking": value, "enable_thinking": value}
            )
            expected = self.chat(self.off, request=request, messages=messages)
            self.assertEqual(expected, self.chat(request=request, messages=messages))
            before = self.cache.snapshot()["reused_tokens"]
            self.assertEqual(expected, self.chat(request=request, messages=messages))
            self.assertGreater(self.cache.snapshot()["reused_tokens"], before)
        before = self.cache.snapshot()["reused_tokens"]
        request = ChatCompletionRequest(chat_template_kwargs={"thinking": "false"})
        self.assertEqual(
            self.chat(self.off, request=request, messages=messages),
            self.chat(request=request, messages=messages),
        )
        self.assertEqual(self.cache.snapshot()["reused_tokens"], before)

    def test_long_real_ids_tools_and_default_online_false(self):
        for text in (
            " hello" * 198_960,
            "第九章：绿色能源。Runtime cache/调度🙂。" * 13_500,
        ):
            messages = [
                *self.messages,
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": text},
            ]
            self.assertEqual(
                self.chat(self.off, messages=messages, tools=self.tool),
                self.chat(messages=messages, tools=self.tool),
            )
            self.assertEqual(
                self.chat(self.off, messages=messages, tools=self.tool),
                self.chat(messages=messages, tools=self.tool),
            )
        self.assertGreater(self.cache.snapshot()["reused_tokens"], 100_000)
        self.cache.shared_store.get.assert_not_called()
        self.cache.shared_store.put.assert_not_called()

    def test_media_placeholders_before_after_expansion_both_paths(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "图前 hello<tool_call>\r\n"},
                    {"type": "image"},
                    {"type": "text", "text": "中段"},
                    {"type": "image"},
                    {"type": "text", "text": "尾巴 🙂"},
                ],
            }
        ]
        for main in (True, False):
            self.on._process_multimodal_async.reset_mock()
            self.off._process_multimodal_async.reset_mock()
            if main:
                first = self.chat(self.off, messages=messages)
                second = self.chat(messages=messages)
            else:
                first = self.render_true(self.off, messages, "alpha")
                second = self.render_true(self.on, messages, "alpha")
            self.assertEqual(first, second)
            self.on._process_multimodal_async.assert_awaited_once()
            self.assertEqual(
                self.on._process_multimodal_async.await_args,
                self.off._process_multimodal_async.await_args,
            )
        self.assertGreaterEqual(self.cache.snapshot()["encoded_requests"], 2)

    def test_salt_isolation_and_no_kv_salt_change(self):
        self.chat()
        self.assertEqual(self.cache.snapshot()["hit_segments"], 0)
        self.chat(request=ChatCompletionRequest(cache_salt="bravo"))
        self.assertEqual(self.cache.snapshot()["hit_segments"], 0)
        self.chat()
        self.assertGreater(self.cache.snapshot()["hit_segments"], 0)
        before = self.cache.snapshot()
        for salt in (None, ""):
            _, [out] = self.chat(request=ChatCompletionRequest(cache_salt=salt))
            self.assertNotIn("cache_salt", out)
        self.assertEqual(before, self.cache.snapshot())
        _, [out] = self.chat()
        self.assertEqual(out["cache_salt"], "alpha")
        for key in self.cache.entries:
            self.assertEqual(len(key), 3)  # shared-readable entries use two fields

    def test_shared_cpu_segments_preserve_engine_namespace(self):
        renderer = self.renderer(True, shared=True)
        self.addCleanup(renderer._executor.shutdown)
        cache = renderer._glm53_native_cache.cache
        previous = 0
        for n, salt in enumerate((None, "alpha", "bravo", None)):
            req = ChatCompletionRequest(cache_salt=salt)
            result = self.chat(renderer, request=req)
            self.assertEqual(result, self.chat(self.off, request=req))
            self.assertEqual(result[1][0].get("cache_salt"), salt)
            hits = cache.snapshot()["hit_segments"]
            if n:
                self.assertGreater(hits, previous)
            previous = hits
        changed = [{"role": "user", "content": "distinct unrelated input"}]
        self.assertEqual(self.chat(renderer, messages=changed),
                         self.chat(self.off, messages=changed))

    def test_timed_wrapper_tokenize_false_and_fallbacks(self):
        async def check():
            for renderer, salt, tok_params, fail in (
                (self.on, "alpha", self.settings, False),
                (self.on, "alpha", self.settings, True),
                (self.on, None, self.settings, False),
                (self.off, "alpha", self.settings, False),
                (
                    self.on,
                    None,
                    replace(self.settings, return_token_offsets=True),
                    False,
                ),
                (
                    self.on,
                    None,
                    replace(self.settings, truncate_prompt_tokens=5),
                    False,
                ),
            ):
                with self.subTest(
                    enabled=renderer is self.on,
                    salted=bool(salt),
                    offsets=tok_params.return_token_offsets,
                    truncation=tok_params.truncate_prompt_tokens,
                    fault=fail,
                ):
                    _, prompt = await renderer.render_messages_async(
                        self.messages,
                        ChatParams(
                            chat_template=self.template,
                            chat_template_kwargs={"tokenize": False},
                            _hf_chat_segment_salt=salt
                            if tok_params._supports_hf_chat_segments()
                            else None,
                        ),
                    )
                    self.assertIsInstance(prompt["prompt"], str)
                    if salt is not None:
                        prompt["cache_salt"] = salt
                    expected_prompt = {
                        k: v for k, v in prompt.items() if isinstance(k, str)
                    }
                    expected = self.off._tokenize_prompt(expected_prompt, tok_params)
                    before = self.cache.snapshot().get("encoded_requests", 0)
                    cache = renderer._glm53_native_cache
                    with patch.object(
                        cache.cache, "encode", wraps=cache.cache.encode
                    ) as encode:
                        if fail:
                            encode.side_effect = ValueError("offline fault")
                        actual = await renderer._tokenize_prompt_async(
                            prompt, tok_params
                        )
                        self.assertEqual(
                            encode.call_count, int(renderer is self.on and bool(salt))
                        )
                    self.assertEqual(actual, expected)
                    if salt is None:
                        self.assertNotIn("cache_salt", actual)
                    if tok_params.return_token_offsets:
                        self.assertIn("prompt_token_offsets", actual)
                    if tok_params.truncate_prompt_tokens is not None:
                        self.assertEqual(
                            len(actual["prompt_token_ids"]),
                            tok_params.truncate_prompt_tokens,
                        )
                    self.assertEqual(
                        self.cache.snapshot().get("encoded_requests", 0) - before,
                        int(renderer is self.on and bool(salt) and not fail),
                    )

        asyncio.run(check())

    def test_optout_paths_and_no_json_control(self):
        for request in (
            ChatCompletionRequest(echo=True),
            ChatCompletionRequest(return_prompt_text=True),
            ChatCompletionRequest(chat_template="{{ messages[0].content }}"),
            ChatCompletionRequest(
                cache_salt=None,
                chat_template_kwargs={
                    "_hf_chat_segment_salt": "forged",
                    "segment": "forged",
                },
            ),
            ChatCompletionRequest(
                chat_template_kwargs={"sanitize_control_tokens": True}
            ),
            ChatCompletionRequest(chat_template_kwargs={"truncation": False}),
        ):
            with self.subTest(request=request):
                # Newer HF versions reject control-token sanitization on
                # tokenize=False. Both paths must preserve that exact error.
                try:
                    expected = self.chat(self.off, request=request)
                except VLLMValidationError as exc:
                    self.assertEqual(request.chat_template_kwargs,
                                     {"sanitize_control_tokens": True})
                    self.assertIn("requires `tokenize=True`", str(exc))
                    with self.assertRaises(VLLMValidationError) as ctx:
                        self.chat(request=request)
                    self.assertEqual(str(ctx.exception), str(exc))
                else:
                    self.assertEqual(expected, self.chat(request=request))
        for kws in (
            dict(return_token_offsets=True),
            dict(truncate_prompt_tokens=12),
            dict(truncation_side="left", truncate_prompt_tokens=12),
            dict(add_special_tokens=True),
            dict(pad_prompt_tokens=80),
            dict(do_lower_case=True),
            dict(needs_detokenization=True),
        ):
            params = replace(self.settings, **kws)
            self.assertEqual(
                self.chat(self.off, settings=params), self.chat(settings=params)
            )
        for kwargs in ({"tokenize": True}, {"tokenizer_kwargs": {}}, {"padding": True}):
            with self.assertRaisesRegex(VLLMValidationError, "server-owned"):
                self.chat(request=ChatCompletionRequest(chat_template_kwargs=kwargs))
        self.assertEqual(self.cache.snapshot()["cache_entries"], 0)

    def test_overflow_error_and_backend_failure_fall_back(self):
        outcomes = []
        for r in (self.off, self.on):
            with self.assertRaises(VLLMValidationError) as ctx:
                self.chat(r, settings=replace(self.settings, max_total_tokens=5))
            outcomes.append(
                (str(ctx.exception), ctx.exception.parameter, ctx.exception.value)
            )
        self.assertEqual(*outcomes)
        with patch.object(
            self.cache, "encode", side_effect=ValueError("offline fault")
        ):
            self.assertEqual(self.chat(self.off), self.chat())
            self.assertEqual(
                self.render_true(self.off, self.messages, "alpha"),
                self.render_true(self.on, self.messages, "alpha"),
            )

    def test_template_and_media_rejection_still_run(self):
        with self.assertRaisesRegex(VLLMValidationError, "bad media"):
            self.chat(messages=[{"role": "user", "content": "bad media"}])
        self.assertGreater(parse_chat_messages_async.await_count, 0)
        with self.assertRaisesRegex(VLLMValidationError, "sentinel error"):
            self.chat(template="{{ raise_exception('sentinel error') }}")
        self.assertEqual(self.cache.snapshot()["cache_entries"], 0)

    def test_effective_fingerprint_and_model_gate(self):
        cache = self.on._glm53_native_cache
        pooled = wrappers.maybe_make_thread_pool(
            wrappers.get_cached_tokenizer(
                AutoTokenizer.from_pretrained(FIXTURE, local_files_only=True)
            )
        )
        self.assertTrue(cache.supports_hf_chat(pooled, str(FIXTURE)))
        changed = AutoTokenizer.from_pretrained(FIXTURE, local_files_only=True)
        changed.add_tokens(["new-token-not-in-fingerprint"])
        self.assertFalse(cache.supports_hf_chat(changed, str(FIXTURE)))
        standalone = AutoTokenizer.from_pretrained(FIXTURE, local_files_only=True)
        standalone.split_special_tokens = True
        self.assertFalse(cache.supports_hf_chat(standalone, str(FIXTURE)))
        with patch(
            "vllm.tokenizers.glm53_native_cache.EXPECTED_TOKENIZER_SHA256", "wrong"
        ):
            self.assertFalse(cache.supports_hf_chat(pooled, str(FIXTURE)))
        with patch.dict(os.environ, {"VLLM_GLM53_TOKENIZER_CACHE_GIB": "0.01"}):
            config = NS(model_config=NS(hf_config=NS(model_type="qwen")))
            with self.assertRaisesRegex(ValueError, "pinned GLM"):
                make_cache(config, self.tokenizer)


if __name__ == "__main__":
    unittest.main()
