# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave-boundary changes only. No deserialized functions on the wire."""

import asyncio
import hashlib
import os
import types
from pathlib import Path


def load_plugin(digest):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("expected SHA256")
    path = Path(os.environ["GLM_LAB_PLANNERS"]) / (digest + ".py")
    source = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("plugin hash mismatch")
    module = types.ModuleType("lab_" + digest)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


class Lookup:
    """Replace Store admission, not transport, block ownership or hit counts."""

    def __init__(self, store, original, plugin):
        self.store = store
        self.original = original
        self.calls = self.bypassed = 0
        self.bypass = load_plugin(plugin).bypass
        for total, local in [(64, 0), (2048, 0), (8192, 7936)]:
            if type(self.bypass(total, local)) is not bool:
                raise TypeError("expected a synchronous bool predicate")

    def __call__(self, request, num_computed_tokens):
        self.calls += 1
        if (
            request.request_id not in self.store.load_specs
            and self.bypass(request.num_tokens, num_computed_tokens) is True
        ):
            self.bypassed += 1
            return 0, False
        return self.original(request, num_computed_tokens)

    def stats(self):
        return {"calls": self.calls, "bypassed": self.bypassed}


class Slot:
    def __init__(self, target, name, factory):
        self.target = target
        self.name = name
        self.original = getattr(target, name)
        self.factory = factory
        self.active = "baseline"
        self.pending = None

    def run(self, action, key):
        if action == "prepare":
            self.pending = None
            candidate = (
                self.original if key == "baseline" else self.factory(self.original, key)
            )
            self.pending = (key, candidate)
        elif action == "commit":
            if self.pending is None or self.pending[0] != key:
                raise RuntimeError("missing preparation")
            setattr(self.target, self.name, self.pending[1])
            self.active = key
            self.pending = None
        elif action == "discard":
            self.pending = None
        elif action != "status":
            raise ValueError("invalid phase")
        stats = (
            {} if self.active == "baseline" else getattr(self.target, self.name).stats()
        )
        return dict(version=self.active, **stats)


class PlannerSlot:
    """Use the same planner validator on remote DP ranks without a shared FS."""

    def __init__(self, loader):
        self.loader = loader
        self.pending = None
        self.active = "baseline"

    def run(self, action, key):
        if action == "prepare":
            self.pending = None
            self.pending = (key, self.loader(key))
        elif action == "commit":
            if self.pending is None or self.pending[0] != key:
                raise RuntimeError("missing planner preparation")
            self.pending[1]()
            self.active = key
            self.pending = None
        elif action == "discard":
            self.pending = None
        elif action != "status":
            raise ValueError("invalid phase")
        return dict(version=self.active)


def store_slot(connector):
    stores = [
        c
        for c in connector.sub_connectors
        if type(c).__name__ == "MooncakeStoreConnector"
    ]
    (connector,) = stores
    store = connector.connector_scheduler
    if store is None or not store.enable_lookup:
        raise ValueError("need active Mooncake Store lookup")
    return Slot(
        store, "get_num_new_matched_tokens", lambda fn, key: Lookup(store, fn, key)
    )


def validate(rows, size, version=None):
    if len(rows) != size or sorted(row["rank"] for row in rows) != list(range(size)):
        raise ValueError("missing or duplicate DP ranks")
    if len({row["instance"] for row in rows}) != size:
        raise ValueError("duplicate engine identity")
    for row in rows:
        if row.get("error") or (version is not None and row.get("version") != version):
            raise ValueError(
                f"rank {row['rank']}: {row.get('error', 'version mismatch')}"
            )
    return rows


class Discarded(ValueError):
    """No mutation attempted or every rank confirmed discard."""


async def operate(client, size, target, key):
    async def phase(action):
        return await client.call_utility_all_async("lab_step", target, action, key)

    if target not in ("gpu", "store", "idle", "planner", "graph") or (
        target == "idle" and key != "status"
    ):
        raise Discarded("unknown operation")
    # A completed HTTP stream can precede the final async engine cleanup.
    # Wait only here, never in the scheduling or GPU loop.
    deadline = asyncio.get_running_loop().time() + 3
    while True:
        idle = await client.call_utility_all_async(
            "lab_step", "idle", "status", "status"
        )
        if not any(r.get("busy") for r in idle):
            validate(idle, size)
            break
        if asyncio.get_running_loop().time() >= deadline:
            raise Discarded("still draining")
        await asyncio.sleep(0.025)
    if target == "idle":
        return idle
    if target == "planner" and os.environ.get("GLM_LAB_WIDE") != "1":
        raise Discarded("use glm_lab.control for local planners")

    def check_group(rows):
        if [(r["rank"], r["instance"]) for r in rows] != [
            (r["rank"], r["instance"]) for r in idle
        ]:
            raise RuntimeError("engine identity changed")
        if len({r["version"] for r in rows}) != 1:
            raise RuntimeError("inconsistent active revisions")

    if key == "status":
        try:
            rows = validate(await phase("status"), size)
        except Exception as exc:
            raise Discarded(str(exc)) from exc
        check_group(rows)
        return rows
    try:
        prepared = validate(await phase("prepare"), size)
        check_group(prepared)
        if target == "graph" and len({r["plan"] for r in prepared}) != 1:
            raise ValueError("different capture plans across ranks")
    except Exception as exc:
        rows = validate(await phase("discard"), size)
        check_group(rows)
        raise Discarded(str(exc)) from exc
    if target == "graph" and prepared[0]["plan"].startswith("capture:"):
        # Forward contains collectives. Never enter capture while another rank
        # could still fail a local preflight, and never retry a failed capture.
        built = validate(await phase("capture"), size)
        check_group(built)
        if len({r["evidence"] for r in built}) != 1:
            raise RuntimeError("graph coverage differs across ranks")
    expected = "baseline" if target == "graph" and key == "drop" else key
    rows = validate(await phase("commit"), size, expected)
    check_group(rows)
    return rows
