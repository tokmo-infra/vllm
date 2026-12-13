# Kimi K3.1 API compatibility

## Incremental tool arguments (2026-12-10)

With `--tool-call-parser kimi_k3`, streamed tool calls announce their ID and
function name when the call opens. String arguments, including generated code,
are JSON-escaped and emitted incrementally before the argument or call closes.
Clients concatenate `delta.tool_calls` argument fragments by `index` and parse
the completed JSON before executing the tool. No additional flag is required.

Non-string arguments are emitted when that argument closes, after JSON decoding
and normalization. Large objects or arrays can therefore still produce gaps in
the stream. This change does not add SSE heartbeats or change proxy timeouts.
Duplicate argument keys keep the first value in both streaming and non-streaming
responses; later duplicates cannot replace text already sent to the client.

The parser backports upstream [#67021](https://github.com/vllm-project/vllm/pull/67021)
and [#71657](https://github.com/vllm-project/vllm/pull/71657). Source availability
does not imply that an existing engine process has been updated.

## Anthropic-defined tool declarations (2026-12-09)

Messages and count_tokens accept the versioned declarations below without a
caller-supplied `input_schema`, alongside ordinary custom tools. Previously a
validator rejected every type except `custom` before inference.

| Tool family | Accepted version suffixes |
| --- | --- |
| bash | 20250124 |
| text_editor | 20250124, 20250429, 20250728 |
| code_execution | 20250522, 20250825, 20260120, 20260521 |
| web_search | 20250305, 20260209, 20260318 |
| web_fetch | 20250910, 20260209, 20260309, 20260318 |
| memory | 20250818 |
| tool_search_tool_regex / tool_search_tool_bm25 | 20251119, unversioned aliases |
| browser_toolset / computer_toolset | 20260801 |

This is a **client-executed function adapter**. Known declarations receive input
schemas and remain in the model's tool inventory. Calls return `tool_use` and
require the caller to execute the tool and supply `tool_result`. The adapter
does not supply Anthropic's hosted search, fetch, code sandbox, programmatic
calling or automatic tool-search loop; it does not emit fabricated
`server_tool_use` results. Code execution is exposed as a client function taking
`code`, including declarations of newer hosted-runtime versions.

Declaration options, including `allowed_callers`, `cache_control`, `max_uses`,
`user_location` and `response_inclusion`, survive request parsing and are made
available in the model's tool description. They do not install execution,
domain, quota, result-filtering or cache-lease policies. An application using
these options must enforce their execution semantics in its tool adapter.

Browser/computer toolsets can omit `name`. They expand into member functions
using SDK 2.10.0 input schemas, with namespaced internal names to avoid clashes
between families. JSON and SSE return the member name and `toolset_name`, and
assistant history converts these back on subsequent turns. Per-member
`enabled` settings are honored; optional browser members remain disabled by
default. Unknown tool versions, incorrect fixed names and malformed toolset
configuration still fail validation. Custom tools still require `input_schema`.
Deferred toolset members are not supported and fail explicitly; ordinary
deferred function declarations retain their existing activation behavior.

The regression fixture reconstructs 26 declaration variants from the Tencent
screenshots, with JSON and SSE coverage; it is not the original report payload.
The existing Anthropic CI job also selects a real `RemoteOpenAIServer` regression
that requires a bash tool call, including streamed arguments.

See the [Anthropic tool reference](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference)
for the distinction between client tools, toolsets and hosted server tools.

## Messages adaptive thinking (2026-12-09)

K31 Messages accepts `thinking: {"type": "adaptive"}` with no fixed thinking
budget, including `max_tokens: 1`, JSON and SSE. The existing native effort
levels `low`, `high` and `max` are preserved; the K31 default remains `max`.
The gateway must forward adaptive thinking instead of rejecting it as an attempt
to turn reasoning off. The backend already supports this request conversion.

The `display` values `omitted` and `summarized` are accepted. This change fixes
request acceptance, not display rendering: the existing backend still returns
reasoning, as documented on `AnthropicThinkingConfigAdaptive`.

## Stops with disabled thinking (2026-12-09)

When thinking is disabled, the native K31 prompt already ends with the response
channel marker. Chat Completions, Messages and Responses now activate stop-string
matching immediately in that case. Previously they waited for the model to
generate the same marker again, so `STOP` and the text after it leaked into the
response despite a configured stop sequence.

The decision uses the rendered prompt, including template-level thinking
controls. With thinking enabled, matching still starts after the generated
response marker; a marker from an earlier conversation turn does not activate
stops in the current thinking block. JSON and SSE use the engine's truncation
and matched-stop metadata, including the Messages `stop_sequence` reason.

## Messages stop reasons (2026-12-09)

K31 Messages reports `stop_reason: "stop_sequence"` and the actual matched
string in `stop_sequence` when a configured stop sequence ends generation,
for both JSON responses and the terminal SSE `message_delta`. This follows
the [Messages stop-reason contract](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons).
The previous K31 override incorrectly paired `end_turn` with a matched string.

Natural EOS and integer stop-token IDs retain `end_turn` with a null
`stop_sequence`; length limits retain `max_tokens`. Complete tool calls retain
`tool_use`, while a stop sequence cutting an incomplete tool call short reports
`stop_sequence`. Generation, output truncation and token usage are unchanged.

## Prompt cache options (2026-12-09)

K31 Chat Completions and Responses accept `prompt_cache_options` with
`mode: "implicit" | "explicit"` and `ttl: "5m" | "30m" | "1h"`, including
streaming requests. The existing defaults remain `implicit` and `5m`.
Responses echoes the accepted values. Invalid modes, TTLs or object types
return HTTP 400 identifying `prompt_cache_options`.

These fields provide request compatibility. Both modes retain the existing
capacity-based prefix cache; they do not create timed leases, reserve cache
entries for 30 minutes, disable automatic prefix reuse, or fabricate cache
usage. The Messages `cache_control` contract remains `5m`/`1h`.

The regression covers Tencent's `implicit/explicit + 30m` combinations in
JSON and SSE, existing cache tiers, invalid values, request serialization,
Responses metadata and the absence of engine TTL lease arguments.

Validation used the real Chat/Responses HTTP routes, native K31 tokenizer and
parser, and token samples generated by the existing K31 engine. All 32 candidate
checks passed, including the four reported Chat combinations changing from 400
on the baseline to 200 on the candidate, SSE terminal events and usage, and
invalid parameters rejected before inference. External engine transport was
adapted for isolated validation; this was not a production rollout or a replay
of the complete Tencent report. The related CPU suite passed 94 tests; the
small-model `RemoteOpenAIServer` regression is selected by the existing Chat
Completions CI job.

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

### Terminal-space continuation repair

K31 can tokenize the final space of `"return a + "` separately. With a
continuation the native tokenizer can instead encode `" b"` as a single
token. The opt-in repair lets the model choose that token while returning
only `"b"` to the caller.

Enable the following processor on both sides of a K31 GPU V2 prefill/decode
pair with the same local `tiktoken.model`. Keep mixed versions in separate
router pools. Roll back both sides together.

```sh
--logits-processors vllm.v1.worker.gpu.sample.logits_processor.kimi_partial:KimiPartialSpaceLogitsProcessor
```

Only Chat assistant continuations ending in U+0020 trigger the repair.
The renderer rewinds the final whitespace run to a whole token and UTF-8
boundary, preserving the original bytes. This includes tabs and line breaks
before the final space. The original path handles tails exceeding 512 bytes,
bounding the size of the per-byte vocabulary masks. Ordinary requests,
newline-only endings and render-only inputs keep their original prompt.

The sampler constrains committed and speculative tokens until the prefix is
complete. The detokenizer removes the replay before stop matching and SSE
chunking. Sampled token IDs and logprobs still describe the actual tokens.
Input usage reflects the rewound prompt. Output usage and token limits include
replay tokens, so a small budget can end with an empty visible continuation
and `finish_reason: length`.

Healed requests reject beam search, truncation, bad words, thinking-token
budgets and incompatible allowed-token lists. Existing partial restrictions
on structured output and tools still apply. The server rejects mismatched
prefill prompt IDs. Client template kwargs and `vllm_xargs` cannot enable
replay.

Test the paired deployment with exact whitespace, stop and streaming checks,
then run the original code continuation and the protocol and cache suites
through an isolated gateway.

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
