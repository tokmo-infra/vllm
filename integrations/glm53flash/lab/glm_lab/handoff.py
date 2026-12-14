# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Change the lab client's endpoint between waves. No public traffic or Docker API."""

import argparse
import fcntl
import json
import os
import time
import urllib.request
import uuid
from pathlib import Path

from .control import private
from .metrics import attribute, snapshot
from .restart import command
from .screen import validate, wave


def endpoints(port):
    req = f"http://127.0.0.1:{port}/workers"
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=3
    ) as r:
        workers = json.load(r)["workers"]
    if not workers or any(not w["is_healthy"] or w["load"] for w in workers):
        raise RuntimeError("router not healthy and idle")
    return {
        kind: sorted(w["url"] for w in workers if w["worker_type"] == kind)
        for kind in ("prefill", "decode")
    }


def inspect_pair(active, spare, size):
    def check(pool):
        urls = pool["prefill"]
        if (
            not urls
            or len(urls) != size
            or len(set(urls)) != size
            or not pool["decode"]
        ):
            raise ValueError("invalid endpoints")
        hosts = {url.rsplit("@", 1)[0] for url in urls}
        (host,) = hosts
        if sorted(urls) != sorted(f"{host}@{i}" for i in range(size)):
            raise ValueError("invalid rank set")
        return host

    a, b = check(active), check(spare)
    if a == b or active["decode"] != spare["decode"]:
        raise ValueError("need disjoint P and identical D")
    return b + "/metrics"


def identity(root, size):
    from .live import validate as ranks

    rows = command(root, dict(target="gpu", key="status"))["ranks"]
    return [(r["instance"], r["worker_pid"]) for r in ranks(rows, size, "baseline")]


def select(path, port):
    temp = path.with_suffix(".tmp")
    temp.write_text(str(port))
    os.replace(temp, path)


def run(args):
    active = args.root / "router.port"
    if active.exists() and active.read_text() != str(args.old):
        raise ValueError("unexpected active router")
    args.key = args.key_file.read_text().strip()
    args.timeout, args.output, args.fixed = 60, 512, False
    args.concurrency = args.size

    def ask(port, tag, prime):
        args.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        return wave(args, plans, tag, prime, "A")

    plans = [(4096, 1024)] * args.size
    salt = uuid.uuid4().hex
    probe = ask(args.new, uuid.uuid4().hex, True)
    if any("error" in r for r in probe["rows"]):
        raise RuntimeError("standby failed inference")
    prime = ask(args.old, salt, True)
    if any(r.get("cached") != 0 for r in prime["rows"]):
        raise RuntimeError("not a cold source")
    origin = identity(args.root, args.size)
    standby = identity(args.spare, args.size)
    if {x[0] for x in origin} & {x[0] for x in standby}:
        raise ValueError("shared engine identity")
    metrics = inspect_pair(endpoints(args.old), endpoints(args.new), args.size)
    before = snapshot(metrics, args.size)
    start = time.monotonic()
    select(active, args.new)
    try:
        hot = ask(int(active.read_text()), salt, False)
        elapsed = time.monotonic() - start
        validate(prime["rows"], hot["rows"], plans)
        proof = attribute(before, snapshot(metrics, args.size), hot)
        if (
            not proof["aligned"]
            or proof["totals"]["local_cache_hit"]
            or not all(r["external_kv_transfer"] for r in proof["per_rank"].values())
            or identity(args.spare, args.size) != standby
        ):
            raise RuntimeError("external KV or engine mismatch")
    except BaseException:
        select(active, args.old)
        raise
    return dict(
        old=origin, new=standby, prime=prime, hot=hot, proof=proof, cut_to_ok_s=elapsed
    )


def main():
    p = argparse.ArgumentParser()
    for name in ("old", "new", "size"):
        p.add_argument("--" + name, type=int, required=True)
    for name in ("root", "spare", "key-file"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    with (
        (args.root / "handoff.lock").open("a") as one,
        (args.spare / "handoff.lock").open("a") as two,
    ):
        for file in one, two:
            private(Path(file.name).parent)
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(run(args)))


if __name__ == "__main__":
    main()
