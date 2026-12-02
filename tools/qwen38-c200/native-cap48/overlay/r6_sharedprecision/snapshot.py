# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Private drain-only IPC counter reader; idle on accept during serving."""

import json
import logging
import os
import socket
import threading
import time
from pathlib import Path

ROOT = Path("/r6-sharedprecision-control")
logger = logging.getLogger(__name__)


def start_snapshot_reader(native):
    endpoint = ROOT / f"rank-{native.rank}.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(endpoint))
        # The host parent is private (0700); the operator may differ from the
        # container UID. No HTTP, network listener, executable RPC, or polling.
        endpoint.chmod(0o666)
        server.listen(1)
        thread = threading.Thread(
            target=serve, args=(server, native), name="r6-native-drain", daemon=True
        )
        thread.start()
    except BaseException:
        server.close()
        raise


def serve(server, native):
    import torch

    while True:
        client, _ = server.accept()
        with client:
            client.settimeout(3)
            try:
                with client.makefile("rb") as fp:
                    if fp.readline(16) != b"snapshot\n":
                        continue
                device = native.worker.device
                with torch.accelerator.device_index(device.index):
                    torch.accelerator.synchronize(device)
                    values = native.ipc.ext.counters()
                record = dict(
                    run=native.run,
                    rank=native.rank,
                    world=native.world,
                    local_experts=native.local,
                    capacity=native.ipc.num_max_tokens_per_rank,
                    method=native.spec_method,
                    draft_steps=native.worker.num_speculative_steps,
                    verify_width=native.width,
                    uuid=native.uuid,
                    pid=os.getpid(),
                    read_unix_ns=time.time_ns(),
                    layers=native.layers,
                    buckets=native.buckets,
                    native_layer_calls=values[5],
                    native_errors=values[3],
                )
            except Exception as error:
                logger.exception("R6_NATIVE_SNAPSHOT failed")
                record = {"error": repr(error)}
            try:
                client.sendall(json.dumps(record).encode() + b"\n")
            except OSError:
                logger.warning("R6_NATIVE_SNAPSHOT reader disconnected")
