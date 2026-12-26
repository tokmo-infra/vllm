# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional, process-local observer for a node-local prefill DP group."""

import faulthandler
import gc
import os
import threading
import time
from pathlib import Path

ENABLED = (
    os.environ.get("DS1214_ROLE") == "prefill"
    and os.environ.get("DS1214_FLOW_AUDIT") == "1"
)
_directory = os.environ.get("DS1214_FLOW_DIR") if ENABLED else None
_pid = None
_active = None
_phase = "idle"
_scheduled = None


def begin(wave, step):
    global _active, _phase, _scheduled
    _phase = "input"
    _scheduled = None
    _active = (time.monotonic(), wave, step)


def phase(name):
    global _phase
    _phase = name


def scheduled(output):
    global _scheduled
    _scheduled = (
        output.total_num_scheduled_tokens,
        len(output.num_scheduled_tokens),
        max((len(r.prefill_token_ids) for r in output.scheduled_new_reqs), default=0),
    )
    phase("execute" if output.total_num_scheduled_tokens else "no_forward")


def idle():
    global _active, _scheduled
    _active = _scheduled = None
    phase("idle")


def _stamp(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def _dump(path, rank, stamp):
    # Replace a ring slot atomically. Never log frame locals or token IDs.
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        print(
            f"trigger={stamp} wall_ns={time.time_ns()} mono={time.monotonic():.6f} "
            f"pid={os.getpid()} dp={rank} start_wave_step={_active} phase={_phase} "
            f"tokens_reqs_maxnew={_scheduled} gc={gc.get_count()}",
            file=f,
        )
        print("gc_collections", [g["collections"] for g in gc.get_stats()], file=f)
        f.flush()
        faulthandler.dump_traceback(file=f, all_threads=True)
        for t in threading.enumerate():
            print(hex(t.ident or 0), t.native_id, t.name, file=f)
        for name, keys in (
            ("self/status", ("VmRSS:", "VmPin:", "VmLck:", "RssAnon:")),
            ("vmstat", ("compact_", "allocstall", "pgscan_direct", "pgmajfault")),
            ("pressure/memory", ("some ", "full ")),
        ):
            try:
                for line in (Path("/proc") / name).read_text().splitlines():
                    if line.startswith(keys):
                        print(name, line, file=f)
            except OSError:
                pass
    tmp.replace(path)


def _watch(folder, rank, threshold, seen):
    trigger = folder / "capture"
    next_dump = 0.0
    last_trigger = 0
    slot = 0
    while True:
        time.sleep(0.2)
        now = time.monotonic()
        try:
            stamp = _stamp(trigger)
            if now < next_dump:
                # A peer may have started its cooldown before we saw the
                # previous trigger. Leave its next round pending until ours ends.
                if stamp - last_trigger < 10_000_000_000:
                    seen = stamp
                continue
            active = _active
            if stamp and stamp != seen:
                seen = stamp
            elif threshold and active and now - active[0] >= threshold:
                trigger.touch()
                seen = _stamp(trigger)
            else:
                continue
            _dump(folder / f"dp{rank}-{os.getpid()}-{slot}.stack", rank, seen)
            slot = (slot + 1) % 4
            last_trigger = seen
            next_dump = now + 10
        except Exception:
            # Diagnostics must not take down inference on a full disk.
            time.sleep(10)


def start(rank, logger):
    global _pid
    if not _directory or _pid == os.getpid():
        return
    try:
        folder = Path(_directory)
        info = folder.stat()
        if not folder.is_dir() or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("use a private directory owned by the serving user")
        threshold = float(os.environ.get("DS1214_FLOW_STALL_S", "0"))
        if not 0 <= threshold < float("inf"):
            raise ValueError("invalid DS1214_FLOW_STALL_S")
        threading.Thread(
            target=_watch,
            args=(folder, rank, threshold, _stamp(folder / "capture")),
            name="prefill-watch",
            daemon=True,
        ).start()
        _pid = os.getpid()
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("P stack observer disabled: %s", exc)
