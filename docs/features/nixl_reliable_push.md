# Reliable NIXL push control

`push_reliable_control` is an opt-in control protocol for the WRITE-based NIXL
connector. Enable it on **both** the prefill and decode workers:

```json
{
  "kv_connector": "NixlConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "transfer_mode": "push",
    "push_reliable_control": true,
    "push_registration_timeout": 120,
    "push_cancel_timeout": 30,
    "push_control_retry_interval": 0.25
  }
}
```

Use the appropriate existing `kv_role` for each deployment. Data and expert
parallelism are supported; attention TP, PP, PCP and DCP must each be 1. Other
layouts fail at startup. This experimental protocol is not wire-compatible with
legacy push control: peers must run the same protocol, even if handshake hash
checking is disabled. No session affinity or `X-Dynamo-Session-ID` is required.
Keep the automatically generated NIXL engine IDs and replace the whole model
server on worker failure. Reusing a fixed engine ID across worker incarnations
is unsupported: it would reuse the identity that fences old control messages.

KV data still travels through NIXL WRITE. A separate nonblocking TCP channel
carries registrations, status, cancellation and release acknowledgments. Each
worker binds an ephemeral TCP port on `VLLM_NIXL_SIDE_CHANNEL_HOST` and advertises
it in the existing NIXL handshake. The address and port must be reachable between
workers. Use the same trusted network boundary as the existing NIXL side channel;
the control channel does not add authentication or encryption.

Registrations use the exact `remote_request_id` already returned by P, together
with D's worker incarnation and a per-peer sequence number. They do not infer an
attempt by stripping request-ID suffixes. Retries query the existing transfer;
they never submit another WRITE. After D acknowledges a terminal result, a
sequence watermark fences delayed messages while allowing per-request state to
be reclaimed.

P sends a successful result only after all WRITE handles have completed and
been released. D ignores the legacy NIXL completion notification in this mode.
On a receive timeout or client cancellation, D requests cancellation and retains
its destination blocks until P acknowledges that no WRITE can still touch them.
An already submitted WRITE drains normally; the connector does not pretend that
an in-flight DMA was cancelled. Failed transfers report failure after handle
reclamation, allowing scheduler admission slots to recover.

If P cannot prove quiescence within `push_cancel_timeout`, the worker fails closed
with its destination blocks still pinned. The deployment supervisor must replace
the failed worker group. This preserves memory safety through partitions; it does
not promise successful requests during permanent transport or node failures.
Do not replace this behavior with a timer that frees potentially writable blocks.

Every minute the worker logs `Reliable push control` counters and pending receive,
active WRITE and terminal-record counts. Check receive timeouts, cancellation,
failed WRITEs and worker restarts alongside request failure rate. The control
record limit is 65,536 per worker/peer; exhausted control bookkeeping applies
backpressure or fails closed instead of discarding replay protection.

Regression tests use real TCP sockets with lost registration and completion
messages, repeated and changed registrations, cancellation before/after WRITE,
unreachable peers, failed transfers, and sustained sequence reclamation:

```bash
.venv/bin/python -m pytest -v \
  tests/v1/kv_connector/unit/test_nixl_push_control.py \
  tests/v1/kv_connector/unit/test_nixl_push_connector.py
```
