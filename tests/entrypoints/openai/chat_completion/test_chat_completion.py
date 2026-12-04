# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import openai  # use the official client for correctness check
import pytest
import pytest_asyncio

from tests.utils import RemoteOpenAIServer

# any model with a chat template defined in tokenizer_config should work here
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def test_deepseek_stop_preserves_reasoning():
    """Exercise the DeepSeek HTTP contract with small real thinking weights."""
    import json

    import httpx

    name = "deepseek-v4.1-flash-1017"
    args = [
        "--served-model-name",
        name,
        "--reasoning-parser",
        "deepseek_v41",
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.1",
    ]
    with (
        RemoteOpenAIServer(
            "Qwen/Qwen3-0.6B", args, env_dict={"VLLM_USE_RUST_FRONTEND": "0"}
        ) as server,
        httpx.Client(timeout=120) as client,
    ):
        for thinking in (True, False):
            expected = None
            for stream in (False, True):
                body = {
                    "model": name,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Copy precisely the following string verbatim, "
                                "with no added spaces, quotes or commentary: "
                                "ALPHA|HALT|OMEGA"
                            ),
                        }
                    ],
                    "max_tokens": 1024,
                    "temperature": 0,
                    "seed": 0,
                    "thinking": {"type": "enabled" if thinking else "disabled"},
                    "stop": [" ", "|HALT|"],
                    "stream": stream,
                }
                if expected is None:
                    control = client.post(
                        server.url_for("v1", "chat", "completions"),
                        json={**body, "stop": None, "stream": False},
                    )
                    control.raise_for_status()
                    text = control.json()["choices"][0]["message"]["content"]
                    expected = text.split("|HALT|", 1)[0]
                    assert expected.strip() == "ALPHA"
                response = client.post(
                    server.url_for("v1", "chat", "completions"), json=body
                )
                response.raise_for_status()
                if stream:
                    frames = [
                        line[6:]
                        for line in response.iter_lines()
                        if line.startswith("data: ")
                    ]
                    assert frames.pop() == "[DONE]"
                    choices = [
                        c
                        for frame in frames
                        for c in json.loads(frame).get("choices", [])
                    ]
                    parts = [c["delta"] for c in choices]
                    assert [
                        c["finish_reason"] for c in choices if c.get("finish_reason")
                    ] == ["stop"]
                else:
                    choice = response.json()["choices"][0]
                    assert choice["finish_reason"] == "stop"
                    parts = [choice["message"]]
                assert "".join(p.get("content") or "" for p in parts) == expected
                reasoning = "".join(p.get("reasoning_content") or "" for p in parts)
                assert bool(reasoning) == thinking


def test_deepseek_chat_wire_contract():
    # Only HTTP admission and serialization depend on the served protocol name.
    # Small weights suffice to exercise the actual streaming endpoint.
    import httpx

    name = "deepseek-v4.1-flash-1017"
    args = ["--served-model-name", name, "--max-model-len", "256", "--enforce-eager"]
    with (
        RemoteOpenAIServer(MODEL_NAME, args) as server,
        httpx.Client(timeout=60) as client,
    ):
        url = server.url_for("v1", "chat", "completions")
        body = {
            "model": name,
            "messages": [{"role": "user", "content": "Reply OK"}],
            "temperature": 0,
        }
        invalid_options: list[dict[str, Any]] = [
            {"max_tokens": 393217},
            {"thinking": {"type": "invalid"}},
            {"reasoning_effort": "invalid"},
        ]
        for bad in invalid_options:
            assert client.post(url, json={**body, **bad}).status_code == 400
        import json

        modes: list[tuple[dict[str, Any], bool]] = [
            ({}, True),
            ({"thinking": {"type": "enabled"}}, True),
            ({"thinking": {"type": "disabled"}}, False),
            ({"reasoning_effort": "none"}, False),
            ({"chat_template_kwargs": {"enable_thinking": False}}, False),
            ({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}, False),
            ({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}, True),
        ]
        reasoning_fields = {"reasoning", "reasoning_content"}
        for options, thinking in modes:
            request_body = {**body, "max_tokens": 2, **options}
            result = client.post(url, json=request_body)
            result.raise_for_status()
            message = result.json()["choices"][0]["message"]
            if thinking:
                assert reasoning_fields <= message.keys()
            else:
                assert reasoning_fields.isdisjoint(message), message

            for include_usage in (True, False):
                stream = client.post(
                    url,
                    json={
                        **request_body,
                        "stream": True,
                        "stream_options": {"include_usage": include_usage},
                    },
                )
                stream.raise_for_status()
                events = [
                    line[6:]
                    for line in stream.iter_lines()
                    if line.startswith("data: ")
                ]
                assert events.pop() == "[DONE]"
                chunks = list(map(json.loads, events))
                assert all(len(chunk["choices"]) == 1 for chunk in chunks)
                if not thinking:
                    assert all(
                        reasoning_fields.isdisjoint(chunk["choices"][0]["delta"])
                        for chunk in chunks
                    )
                assert all(("usage" in chunk) == include_usage for chunk in chunks[:-1])
                assert chunks[-1]["usage"]["completion_tokens"] > 0
                assert chunks[-1]["choices"][0]["finish_reason"] in {"stop", "length"}


@pytest.fixture(scope="module")
def default_server_args():
    return [
        # use half precision for speed and memory savings in CI environment
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "128",
        "--enforce-eager",
        "--enable-per-request-metrics",
    ]


@pytest.fixture(scope="module")
def server(default_server_args):
    with RemoteOpenAIServer(MODEL_NAME, default_server_args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_invalid_json_schema(client: openai.AsyncOpenAI, model_name: str) -> None:
    invalid_json_schema = {
        "$defs": {
            "CarType": {
                "enum": ["sedan", "SUV", "Truck", "Coupe"],
                "title": "CarType",
                "type": "string",
            }
        },
        "properties": {
            "brand": {"title": "Brand", "type": "string"},
            "model": {"title": "Model", "type": "string"},
            "car_type": {"$ref": "#/$defs/CarType"},
            "foo": "bar",
        },
        "required": ["brand", "model", "car_type"],
        "title": "CarDescription",
        "type": "object",
    }
    prompt = (
        "Generate a JSON with the brand, model and car_type of"
        "the most iconic car from the 90's"
    )
    with pytest.raises((openai.BadRequestError, openai.APIError)):
        await client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            extra_body={"structured_outputs": {"json": invalid_json_schema}},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_invalid_regex(client: openai.AsyncOpenAI, model_name: str):
    prompt = (
        "Generate an email address for Alan Turing, who works in Enigma."
        "End in .com and new line. Example result:"
        "alan.turing@enigma.com\n"
    )

    with pytest.raises((openai.BadRequestError, openai.APIError)):
        await client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            extra_body={"structured_outputs": {"regex": r"[.*"}, "stop": ["\n"]},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_invalid_grammar(client: openai.AsyncOpenAI, model_name: str):
    invalid_simplified_sql_grammar = """
        root ::= select_statementinvalidsyntax

        select_statement ::= "SELECT " column " from " table " where " condition

        column ::= "col_1 " | "col_2 "

        table ::= "table_1 " | "table_2 "

        condition ::= column "= " number

        number ::= "1 " | "2 "
    """

    prompt = (
        "Generate an SQL query to show the 'username' and 'email'"
        "from the 'users' table."
    )
    with pytest.raises((openai.BadRequestError, openai.APIError)):
        await client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            extra_body={
                "structured_outputs": {"grammar": invalid_simplified_sql_grammar}
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_empty_grammar(client: openai.AsyncOpenAI, model_name: str) -> None:
    prompt = "Say hello"
    with pytest.raises((openai.BadRequestError, openai.APIError)):
        await client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            extra_body={"structured_outputs": {"grammar": ""}},
        )


# Decode-side token reuse for disaggregated serving. The router forwards the
# prefill stage's prompt token ids in kv_transfer_params so the decode stage
# skips re-tokenizing.

TOKEN_IN_MESSAGES = [{"role": "user", "content": "Hello, how are you today?"}]
DECODE_MESSAGES = [{"role": "user", "content": "unrelated decode-side text"}]


@pytest.mark.asyncio
async def test_kv_transfer_prompt_token_ids_round_trip(client: openai.AsyncOpenAI):
    """Ids forwarded in kv_transfer_params are used verbatim, skipping tokenize.

    The decode request carries different messages, so a response whose
    prompt_token_ids match the forwarded ids proves the ids were used rather
    than the request's own messages. Generated text is not compared across
    requests because vLLM greedy decoding is not bitwise-reproducible.
    """
    baseline = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=TOKEN_IN_MESSAGES,
        max_completion_tokens=16,
        temperature=0,
        extra_body={"return_token_ids": True},
    )
    reused_ids = baseline.prompt_token_ids
    assert reused_ids

    decode = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=DECODE_MESSAGES,
        max_completion_tokens=16,
        temperature=0,
        extra_body={
            "kv_transfer_params": {"prompt_token_ids": reused_ids},
            "return_token_ids": True,
        },
    )

    # The engine saw the forwarded ids, not the decode request's own messages.
    assert decode.prompt_token_ids == reused_ids
    # text-out: reuse still yields a detokenized message.
    assert decode.choices[0].message.content


@pytest.mark.asyncio
async def test_kv_transfer_prompt_token_ids_streaming(client: openai.AsyncOpenAI):
    """Decode-side token reuse streams chat-formatted text-out."""
    baseline = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=TOKEN_IN_MESSAGES,
        max_completion_tokens=16,
        temperature=0,
        extra_body={"return_token_ids": True},
    )
    reused_ids = baseline.prompt_token_ids
    assert reused_ids

    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=DECODE_MESSAGES,
        max_completion_tokens=16,
        temperature=0,
        stream=True,
        extra_body={
            "kv_transfer_params": {"prompt_token_ids": reused_ids},
            "return_token_ids": True,
        },
    )

    content = ""
    delta_token_ids: list[int] = []
    first_chunk = True
    async for chunk in stream:
        if first_chunk:
            # prompt_token_ids arrives once, on the first chunk.
            assert chunk.prompt_token_ids == reused_ids
            first_chunk = False
        if not chunk.choices:
            continue
        if chunk.choices[0].delta.content:
            content += chunk.choices[0].delta.content
        if tids := getattr(chunk.choices[0], "token_ids", None):
            delta_token_ids.extend(tids)

    # streamed text-out, reconstructed from deltas, with generated token ids.
    assert content
    assert delta_token_ids


def _assert_complete_timing_metrics(metrics: object) -> None:
    assert isinstance(metrics, dict)
    timing_fields = {
        "time_to_first_token_ms",
        "generation_time_ms",
        "queue_time_ms",
        "mean_itl_ms",
        "tokens_per_second",
    }
    assert timing_fields <= metrics.keys()
    assert all(metrics[field] >= 0 for field in timing_fields)


@pytest.mark.asyncio
async def test_per_request_metrics_non_streaming(client: openai.AsyncOpenAI):
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Count to four."}],
        max_completion_tokens=4,
        temperature=0,
        extra_body={"min_tokens": 4},
    )

    _assert_complete_timing_metrics(response.model_extra.get("metrics"))


@pytest.mark.asyncio
async def test_per_request_metrics_on_final_usage_chunk(client: openai.AsyncOpenAI):
    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Say hello."}],
        max_completion_tokens=1,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"min_tokens": 1},
    )

    chunks = [chunk async for chunk in stream]
    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert chunk.usage is None
        assert "metrics" not in (chunk.model_extra or {})

    usage_chunk = chunks[-1]
    assert usage_chunk.usage is not None
    assert usage_chunk.choices == []
    metrics = (usage_chunk.model_extra or {}).get("metrics")
    assert isinstance(metrics, dict)
    assert metrics["time_to_first_token_ms"] >= 0
    assert metrics["generation_time_ms"] >= 0
    assert metrics["queue_time_ms"] >= 0
    assert metrics["tokens_per_second"] >= 0
    assert "mean_itl_ms" not in metrics
