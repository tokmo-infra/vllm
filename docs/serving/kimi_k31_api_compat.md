# Kimi K3.1 API compatibility

## Responses output text logprobs (2026-12-07)

K31 Responses `include: ["message.output_text.logprobs"]` returns probabilities
only for sampled tokens in the parsed response text. Reasoning, XTML wrappers
and tool-call tokens are excluded. The original sampled token boundaries and
top candidates are preserved; the parsed text is not tokenized again.

JSON, streaming text deltas and the terminal streamed response use the same
selection. Streaming keeps probability rows while the text parser holds a
partial marker or UTF-8 sequence. Candidate alternatives can still contain
control tokens: those are genuine alternatives at a response-text position.

CPU regression tests cover flat/list probability storage, noncanonical sampled
segmentation, consumed response prefixes, split markers and UTF-8 boundaries.
Native validation used five real K31 generations replayed through the Responses
HTTP route as JSON and three SSE chunk sizes (20 passing checks), with the old
serving implementation reproducing the mixed-channel probabilities. Model text,
sampled probabilities and top candidates were compared exactly. Validation used
an isolated CPU frontend and the existing decode engine; no production rollout
was performed.

## Messages deferred tools (2026-12-07)

K31 Messages and count_tokens hide tools marked `defer_loading: true` until a
tool-result `tool_reference` or system `tool_addition` activates the definition.
Changes are applied in conversation order, so a later `tool_removal` withdraws
an earlier reference. Unknown references are rejected. The resolved list is
used by both the parser and the native tokenizer, including after serializing
the converted Chat request. Non-K31 conversion retains its existing behavior.

## Tencent Responses zero top_p compatibility (2026-12-07)

K31 Responses accepts `top_p: 0` and uses the sampler's greedy path. The public
response preserves `top_p: 0` and the K31 temperature, while the internal sampler
uses temperature 0 and top_p 1. This changes generation, not only the response
metadata. Other explicit sampling values retain the existing validation policy;
Chat and other models retain their existing zero-top_p validation. Validation
uses `tests/entrypoints/openai/test_kimi_k31_controls.py` and a candidate native
Responses renderer with the existing decode engine.

## Responses developer instructions (2026-12-01)

Kimi K3.1's `/v1/responses` accepts `role: "developer"` with string or
`input_text` content, for both JSON and streaming responses. Following the
[official Responses schema](https://platform.kimi.ai/docs/openapi.json), the
backend encodes these messages as system instructions in their original order.
The original input and stored Responses history retain the developer role.
This prevents subsequent turns from dropping developer instructions when
per-request system instructions are replaced.

The normalization applies only to the `kimi_k31` model type in Responses.
Chat Completions, other model types, reasoning-effort handling and prefix-cache
accounting retain their existing behavior.

## Chat compatibility

The customer's dynamic-tool request was rejected before generation: the Router
required system content and discarded message-level tools; the backend also
validated `tool_choice=required` against only top-level tools. Counting zero tool
calls on that HTTP 400 does not measure model tool-choice compliance.

## Official API audit (2026-11-30)

| Contract | Fix / retained behavior |
| --- | --- |
| [Dynamic tool loading](https://platform.kimi.ai/docs/guide/use-dynamic-tool-loading) | Accept tools-only system messages. Preserve declarations in their original positions. Give the backend parser/grammar the union of global and dynamic tools, while the native tokenizer sees only the original global tools at the beginning. Serialization/revalidation must never hoist dynamic tools. Validate complete definitions and reject conflicting names. |
| [Tool choice](https://platform.kimi.ai/docs/guide/use-tool-choice) | Dynamic tools participate in `auto`, `none` and `required`. A named choice remains invalid with K31's mandatory thinking. Keep the existing non-K31 behavior. |
| [Partial mode](https://platform.kimi.ai/docs/guide/use-partial-mode-feature-of-kimi-api) | Preserve the last assistant's `partial` and `name`. Continue its native open response prefix; encode user text as ordinary text, including strings that resemble control tokens. Return only newly generated text. |
| [Tool calling best practices](https://platform.kimi.ai/docs/guide/kimi-k3-tool-calling-best-practice) | Retain reasoning history and dynamic declarations on subsequent turns. Keep tool-result ID validation/reordering; reject missing results as well as duplicate/unknown IDs. |
| [Response format](https://platform.kimi.ai/docs/guide/response_format) | Keep existing JSON schema enforcement. Preserve `function.strict` and future message/function extensions through the Router. |
| [Model parameters](https://platform.kimi.ai/docs/api/models-overview.md) | Retain K31 effort `low/high/max`, default `max`, mandatory thinking, fixed sampling parameters and the existing context/output limits. |
| [Chat API](https://platform.kimi.ai/docs/api/chat) | Keep existing SSE usage opt-in behavior. As a client compatibility extension, ignore `stream_options` on K31 non-streaming requests. Other models retain their existing validation. |

Dynamic tools and partial mode use the HTTP Kimi backend. The generic gRPC
preprocessor returns an explicit unsupported error rather than silently dropping
either feature. No changes are made to the GPU kernels, PD KV transfer, capacity
eviction, media preprocessing, Responses/Messages bridges or cache accounting.
Provider-hosted search, file storage, billing and time-based cache guarantees are
not implemented by this inference service; the existing capacity-based cache
semantics remain in force.

Partial mode currently supports text continuation. Combining it with JSON/schema
constraints returns an explicit 400 because the current engine cannot initialize
a constrained decoder from a consumed prefix. When retaining tool declarations
in a partial request, set `tool_choice: "none"`. These combinations must not
silently return a fresh JSON object or classify the continuation as reasoning.
This is a documented remaining difference from the provider's full API.

## Reproducible deployment bundle

The installer, manifest, CPU and online acceptance scripts are maintained in
`tokmo-infra/router`, branch `xinhao-vllm-router`, under `tokmo/kimi31-api-compat`.

### Backend patch

`backend.patch` is an exact incremental patch against the K31 R7 production
runtime. `backend-manifest.json` records the before/after hashes of every changed
file. `apply_backend.py` stages, compiles and verifies all files before installing;
unknown or mixed baselines are refused. An already-patched runtime is a no-op.

```sh
python3 apply_backend.py --check
python3 apply_backend.py
K31_MODEL_PATH=/model python3 -m unittest discover -s . -v
```

For a source snapshot, pass `--root /path/containing/vllm`. A process restart is
required. Build immutable images from the pinned production images, roll one PD
worker at a time after draining it, and refresh the Router's prefill bootstrap
state after a Prefill restart. Keep rollback images and configuration until the
new revision passes online checks.

Router regression command:

```sh
cargo test --release --locked --lib --test test_extra_args_chat --test test_openai_routing
```

The backend tests use the actual request schema and model tokenizer on CPU.
Online acceptance additionally exercises dynamic required/auto/none, SSE tool
arguments, tool-result continuation, partial completion, JSON output and the
existing production protocol/cache/media checks.
