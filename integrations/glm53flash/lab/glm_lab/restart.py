# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Restart the API PID on an idle lab stack and optionally verify via Router."""

import argparse
import json
import socket
import time
import uuid
from pathlib import Path

from .control import private, receive, send
from .screen import wave


def command(root, op):
    private(root)
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(120)
        conn.connect(str(root / "supervisor.sock"))
        with conn.makefile("rwb") as stream:
            send(stream, {"op": op})
            return receive(stream, limit=65536)


def restart(args):
    start = time.monotonic()
    result = {}
    if args.op == "restart":
        result["prepare"] = command(args.root, "prepare")
    op = "switch" if args.op == "restart" else args.op
    switched_at = time.monotonic()
    result[op] = row = command(args.root, op)
    if op != "switch":
        return result
    ready = time.monotonic()
    if row["previous"] == row["api"] or not row["ranks"]:
        raise ValueError("API process not replaced")
    result.update(
        total_to_health_s=ready - start, switch_to_health_s=ready - switched_at
    )
    if args.key_file:
        args.url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
        args.key = args.key_file.read_text().strip()
        args.timeout, args.output = 60, 512
        args.concurrency, args.fixed = 1, False
        answer = wave(args, [(512, 0)], uuid.uuid4().hex, True)["rows"][0]
        if "error" in answer:
            raise RuntimeError(str(answer))
        result.update(
            answer=answer,
            switch_to_ok_s=time.monotonic() - switched_at,
            total_to_ok_s=time.monotonic() - start,
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument(
        "op", choices=("status", "prepare", "switch", "discard", "restart")
    )
    args = parser.parse_args()
    if bool(args.port) != bool(args.key_file) or (
        args.port and args.op not in ("switch", "restart")
    ):
        parser.error("provide --port and --key-file together for switch/restart")
    print(json.dumps(restart(args)))


if __name__ == "__main__":
    main()
