# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local-only transactions for an isolated, single-host P replica."""

import argparse
import contextlib
import fcntl
import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path

TIMEOUT = 3


def send(stream, data):
    stream.write(json.dumps(data).encode() + b"\n")
    stream.flush()


def receive(stream, limit=4096):
    line = stream.readline(limit + 1)
    if not line.endswith(b"\n") or len(line) > limit:
        raise ValueError("invalid or incomplete control frame")
    data = json.loads(line)
    if not isinstance(data, dict) or "error" in data:
        raise ValueError(str(data))
    return data


def active(root):
    file = root / "active.json"
    if not file.exists():
        return {"epoch": "boot", "policy": "baseline", "previous": "baseline"}
    return json.loads(file.read_bytes())


def private(root):
    st = root.stat()
    if st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise PermissionError("control directory must be private (0700)")


class Endpoint:
    def __init__(self, root, rank, size, prepare, idle):
        private(root)
        self.root, self.rank, self.size = root, rank, size
        self.prepare, self.idle = prepare, idle
        self.admission = threading.Lock()
        self.instance = uuid.uuid4().hex
        # A crashed process leaves its socket on disk. Only its replacement
        # holding this rank's lifetime lock may unlink it.
        self.owner = (root / f"rank-{rank}.lock").open("a")
        fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.current = active(root)
        self.prepare(self.current["policy"])()
        self.sock = socket.socket(socket.AF_UNIX)
        address = root / f"rank-{rank}.sock"
        address.unlink(missing_ok=True)
        self.sock.bind(str(address))
        self.sock.listen(4)
        threading.Thread(target=self.serve, daemon=True, name="lab-control").start()

    def status(self):
        return dict(
            self.current,
            rank=self.rank,
            size=self.size,
            pid=os.getpid(),
            instance=self.instance,
        )

    def serve(self):
        while True:
            conn, _ = self.sock.accept()
            # BufferedWriter.close can re-raise BrokenPipe on an aborted round.
            with contextlib.suppress(OSError), conn, conn.makefile("rwb") as stream:
                conn.settimeout(TIMEOUT)
                try:
                    self.handle(stream)
                except Exception as exc:
                    with contextlib.suppress(OSError, ValueError):
                        send(stream, {"error": str(exc)[:200]})

    def handle(self, stream):
        cmd = receive(stream)
        if cmd == {"op": "status"}:
            send(stream, self.status())
            return
        if cmd == {"op": "idle"}:
            with self.admission:
                if not self.idle():
                    raise ValueError(f"rank {self.rank} busy")
                send(stream, self.status())
            return
        epoch = cmd.get("epoch", "")
        if len(epoch) != 32 or uuid.UUID(hex=epoch).hex != epoch:
            raise ValueError("bad transaction")
        pending = self.root / epoch
        new = json.loads(pending.read_bytes())
        if new["epoch"] != epoch or self.current != active(self.root):
            raise ValueError("stale transaction")
        apply = self.prepare(new["policy"])
        with self.admission:
            if not self.idle():
                raise ValueError(f"rank {self.rank} busy; drain before switching")
            try:
                send(stream, dict(self.status(), prepared=epoch))
                receive(stream)
            finally:
                # Unlink vs atomic rename decides even on controller EOF.
                pending.unlink(missing_ok=True)
                if active(self.root) == new:
                    apply()
                    self.current = new
            send(stream, self.status())


def transact(root, size, policy=None, *, screening=False, idle=False):
    private(root)
    start = time.monotonic_ns()
    with contextlib.ExitStack() as stack:
        if policy is not None and not screening:
            trial = stack.enter_context((root / "screen.lock").open("a"))
            fcntl.flock(trial, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock = stack.enter_context((root / "controller.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = active(root)
        streams = []
        rows = []
        if not 1 <= size <= 64:
            raise ValueError("invalid DP size")
        if policy == "rollback":
            policy = old["previous"]
        epoch = uuid.uuid4().hex
        pending = root / epoch
        cmd = {"op": "idle" if idle else "status"}
        if policy is not None:
            new = dict(epoch=epoch, policy=policy, previous=old["policy"])
            with pending.open("x") as file:
                json.dump(new, file)
            stack.callback(pending.unlink, missing_ok=True)
            cmd = {"epoch": epoch}
        for rank in range(size):
            conn = stack.enter_context(socket.socket(socket.AF_UNIX))
            conn.settimeout(TIMEOUT)
            conn.connect(str(root / f"rank-{rank}.sock"))
            stream = stack.enter_context(conn.makefile("rwb"))
            streams.append(stream)
            send(stream, cmd)
        for rank, stream in enumerate(streams):
            row = receive(stream)
            expected = dict(
                old, size=size, rank=rank, pid=row["pid"], instance=row["instance"]
            )
            if policy is not None:
                expected["prepared"] = epoch
            if row != expected:
                raise ValueError("rank, world size or policy mismatch")
            rows.append(row)
        if policy is not None:
            os.replace(pending, root / "active.json")
            for stream in streams:
                send(stream, {"op": "resume"})
            for rank, stream in enumerate(streams):
                ack = receive(stream)
                if ack != dict(
                    new,
                    size=size,
                    rank=rank,
                    pid=rows[rank]["pid"],
                    instance=rows[rank]["instance"],
                ):
                    raise ValueError("commit acknowledgement mismatch; check status")
                rows[rank] = ack
        return dict(ranks=rows, elapsed_ms=(time.monotonic_ns() - start) / 1e6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument(
        "policy",
        nargs="?",
        help="baseline, rollback, adaptive:512, fixed:512, backfill:512 or SHA:512",
    )
    args = parser.parse_args()
    print(json.dumps(transact(args.root, args.ranks, args.policy)))


if __name__ == "__main__":
    main()
