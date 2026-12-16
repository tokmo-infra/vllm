# Flash 1017 first thinking token

The V2 GPU runner applies this guard to the KV consumer serving
`deepseek-v4.1-flash-1017` with the original Flash tokenizer. The last two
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

## Rollout and rollback

Bind a read-only directory at `/opt/flash1017-rollout`. Set the text file
`bps` to 10000 to enable the guard on all eligible new requests. No separate
route is needed. For a staged rollout, use 100, 1000 or 5000 for 1%, 10%
or 50%, respectively. Replace the file atomically. Each worker
refreshes this value at most once per second on new admissions. A value of
0, an invalid value or a missing file disables the guard. Existing requests
retain their sampling parameters. Selection hashes the internal request ID.
Counters report only registrations and applied masks.
