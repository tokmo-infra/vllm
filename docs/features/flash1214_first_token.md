# Flash 1214 first thinking token

The V2 GPU runner applies this guard to the KV consumer serving
`deepseek-v4.1-flash-1214` with the original Flash tokenizer. The last two
prompt IDs must be the assistant and opening thinking markers. For eligible
requests, the sampler masks the closing marker at the first generated
position only. It leaves the scheduler, caller stop conditions, prompt
logprobs and token accounting unchanged.

A zero thinking budget, structured outputs, allowed IDs and a minimum length
above one retain their original behavior. Truncation or whitespace may
still produce an empty reasoning field.

For a deployment check, send `只回复：OK` with seed 5 and an output cap of
128. Test both streaming and ordinary Chat with thinking on and off.
Verify the final answer, finish reason and reasoning usage. Use an isolated
decoder with the guard enabled when comparing against the original behavior.

The R14 Rust frontend retains the public alias at the HTTP layer while
the Python engine reports the weight path as its served name. Only the
dedicated 1214 decode image may set
TOKMO_FLASH1214_DECODE_MODEL=deepseek-v4.1-flash-1214 to opt in for
the /model mount. Any other alias or KV role remains ineligible.
