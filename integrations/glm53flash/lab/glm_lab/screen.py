# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repeatable, closed-loop warm-prefix screening through the real HTTP path."""

import argparse
import fcntl
import json
import math
import statistics
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .control import transact
from .metrics import attribute, snapshot


def prompt(slot, prefix, delta, salt, output, variant="", fixed=False):
    messages = [
        {"role": "system", "content": f"Test session {slot}. Answer only OK."},
        {"role": "user", "content": " hello" * prefix},
        {"role": "assistant", "content": "OK"},
        {
            "role": "user",
            "content": (variant + " next" * delta if delta else " prime")
            + " Return OK.",
        },
    ]
    return json.dumps(
        dict(
            model="glm-5.3-flash",
            messages=messages,
            cache_salt=salt,
            temperature=0,
            max_tokens=output,
            chat_template_kwargs={"enable_thinking": False},
            stream=True,
            stream_options={"include_usage": True},
            **({"ignore_eos": True, "min_tokens": output} if fixed else {}),
        ),
        separators=(",", ":"),
    ).encode()


def consume(events, start, fixed_tokens=None):
    first = visible = finish = usage = None
    text = []
    done = False
    for raw in events:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if event.get("error") or event.get("object") == "error":
            raise ValueError("SSE error")
        usage = event.get("usage") or usage
        for ch in event.get("choices", []):
            delta = ch.get("delta", {})
            chunk = delta.get("content")
            if first is None and (
                chunk or delta.get("reasoning") or delta.get("reasoning_content")
            ):
                first = time.monotonic() - start
            if chunk:
                if visible is None:
                    visible = time.monotonic() - start
                text.append(chunk)
            finish = ch.get("finish_reason") or finish
    valid = (
        finish == "length" and usage and usage.get("completion_tokens") == fixed_tokens
        if fixed_tokens
        else finish == "stop" and "".join(text).strip() == "OK"
    )
    if not done or not usage or first is None or not valid:
        raise ValueError(
            f"bad answer or terminal: finish={finish}, done={done}, usage={bool(usage)}"
        )
    total = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    output = usage["completion_tokens"]
    if not all(type(x) is int for x in (total, cached, output)) or not (
        0 <= cached < total and output > 0
    ):
        raise ValueError("invalid accounting")
    return dict(
        ttft=first,
        visible=visible,
        seconds=time.monotonic() - start,
        prompt=total,
        cached=cached,
        miss=total - cached,
        output=output,
        finish=finish,
    )


def wave(args, plans, salt, prime, variant=""):
    # Keep payload construction out of the timed window for this microbenchmark.
    bodies = [
        prompt(i, p, 0 if prime else d, f"{salt}-{i}", args.output, variant, args.fixed)
        for i, (p, d) in enumerate(plans)
    ]

    def request(item):
        slot, body = item
        rid = uuid.uuid4().hex
        req = urllib.request.Request(
            args.url,
            data=body,
            headers={
                "Authorization": "Bearer " + args.key,
                "Content-Type": "application/json",
                "X-Request-Id": rid,
            },
        )
        start = time.monotonic()
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                req, timeout=args.timeout
            ) as res:
                result = consume(res, start, args.output if args.fixed else None)
            return dict(slot=slot, id=rid, **result)
        except Exception as exc:
            return dict(
                slot=slot,
                id=rid,
                error=type(exc).__name__,
                detail=str(exc)
                if type(exc) is ValueError
                else getattr(exc, "code", None),
                seconds=time.monotonic() - start,
            )

    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(request, enumerate(bodies)))
    return dict(rows=rows, seconds=time.monotonic() - t)


def validate(prime, hot, plans):
    if len(prime) != len(plans) or len(hot) != len(plans):
        raise ValueError("incomplete wave")
    for i, (_, delta) in enumerate(plans):
        a, b = prime[i], hot[i]
        if a["slot"] != i or b["slot"] != i or "error" in a or "error" in b:
            raise ValueError(f"failed slot {i}")
        if (
            a["cached"] != 0
            or b["cached"] <= 0
            or not 0 <= a["prompt"] - b["cached"] <= 512
        ):
            raise ValueError(f"insufficient prefix reuse at slot {i}")
        if abs(b["miss"] - delta) > 512:
            raise ValueError(f"unexpected miss count at slot {i}")


def summarize(data):
    rows = data["rows"]
    times = sorted(r["ttft"] for r in rows)
    return dict(
        p50=statistics.median(times),
        visible_p50=statistics.median(r["visible"] for r in rows)
        if all(r["visible"] is not None for r in rows)
        else None,
        output=sum(r["output"] for r in rows),
        p95=times[math.ceil(len(times) * 0.95) - 1],
        seconds=data["seconds"],
        miss_tps=sum(r["miss"] for r in rows) / data["seconds"],
        output_tps=sum(r["output"] for r in rows) / data["seconds"],
        min_miss=min(r["miss"] for r in rows),
        max_miss=max(r["miss"] for r in rows),
    )


def compare(base, other):
    pairs = list(zip(base["hot"]["rows"], other["hot"]["rows"], strict=True))
    if not pairs or any(
        any(a[k] != b[k] for k in ("slot", "prompt", "cached", "finish"))
        for a, b in pairs
    ):
        return {"decision": "UNMATCHED"}
    a, b = base["summary"], other["summary"]
    changes = {
        k: round(100 * (b[k] / a[k] - 1), 3)
        for k in ("p50", "p95", "seconds", "miss_tps", "output", "output_tps")
    }
    paired = statistics.median(100 * (y["ttft"] / x["ttft"] - 1) for x, y in pairs)
    decision = "STOP"
    if abs(changes["output"]) > 5:
        return dict(decision="OUTPUT_DRIFT", paired_pct=paired, **changes)
    if (
        changes["p50"] < -3
        and paired < -3
        and changes["p95"] <= 3
        and changes["seconds"] <= 3
        and changes["output_tps"] >= -5
    ):
        decision = "REVERSE_CHECK"
    return dict(decision=decision, paired_pct=paired, **changes)


def switch(args, policy):
    deadline = time.monotonic() + 10
    while True:
        try:
            return transact(args.root, args.ranks, policy, screening=True)
        except ValueError as exc:
            if "busy; drain" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def run(args, plans):
    with (args.root / "screen.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        screen(args, plans)


def shortlist(arms):
    anchor = arms[0]
    checks = [arm for arm in arms[1:] if arm["policy"] == anchor["policy"]]
    candidates = [arm for arm in arms[1:] if arm["policy"] != anchor["policy"]]
    if any(not a.get("p_metrics", {}).get("aligned", True) for a in arms):
        return dict(status="COUNTER_MISMATCH", candidates=[])
    if any("p_metrics" in a for a in arms):
        shares = []
        for arm in arms:
            totals = arm["p_metrics"]["totals"]
            local = totals["local_cache_hit"]
            shares.append(local / (local + totals["external_kv_transfer"]))
        if max(shares) - min(shares) > 0.05:
            return dict(status="CACHE_SOURCE_DRIFT", candidates=[], local_shares=shares)
    if any(
        a["comparison"]["decision"] in ("UNMATCHED", "OUTPUT_DRIFT")
        or abs(a["comparison"]["p50"]) > 5
        or abs(a["comparison"]["seconds"]) > 5
        for a in checks
    ):
        return dict(status="BASELINE_DRIFT", candidates=[])
    keep = [
        a["policy"]
        for a in candidates
        if a["comparison"]["decision"] == "REVERSE_CHECK"
        and all(compare(check, a)["decision"] == "REVERSE_CHECK" for check in checks)
    ]
    return dict(status="SCREEN_ONLY", candidates=keep)


def screen(args, plans):
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    original = transact(args.root, args.ranks)["ranks"]
    result = {
        "concurrency": args.concurrency,
        "plan": plans,
        "arms": [],
        "mode": "length_only" if args.fixed else "answer_ok",
        "output_limit": args.output,
        "shared_prefix": args.shared_prefix,
        "settle_seconds": args.settle,
    }

    def save():
        tmp = args.out / "report.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(args.out / "report.json")

    try:
        for index, policy in enumerate(args.policies):
            receipt = switch(args, policy)
            if [r["instance"] for r in original] != [
                r["instance"] for r in receipt["ranks"]
            ]:
                raise ValueError("EngineCore restarted")
            reuse = args.shared_prefix and index > 0
            salt = result["arms"][0]["salt"] if reuse else uuid.uuid4().hex
            # Distinct first suffix tokens prevent a previous arm seeding the delta.
            variant = chr(65 + index) if args.shared_prefix else ""
            arm = dict(policy=policy, switch=receipt, salt=salt, variant=variant)
            result["arms"].append(arm)
            if reuse:
                arm["prime_from"] = 0
                prime = result["arms"][0]["prime"]
            else:
                arm["prime"] = prime = wave(args, plans, salt, True)
            save()
            if any(r.get("cached") != 0 for r in prime["rows"]):
                raise ValueError("failed or non-cold prime")
            if args.settle and not reuse:
                time.sleep(args.settle)
            if args.p_metrics:
                before = snapshot(args.p_metrics, args.ranks)
            arm["hot"] = wave(args, plans, salt, False, variant)
            save()
            validate(prime["rows"], arm["hot"]["rows"], plans)
            if args.p_metrics:
                arm["p_metrics"] = attribute(
                    before, snapshot(args.p_metrics, args.ranks), arm["hot"]
                )
            if transact(args.root, args.ranks)["ranks"] != receipt["ranks"]:
                raise ValueError("policy drift during wave")
            arm["summary"] = summarize(arm["hot"])
            if len(result["arms"]) > 1:
                arm["comparison"] = compare(result["arms"][0], arm)
            save()
            print(
                json.dumps(
                    [
                        policy,
                        receipt["elapsed_ms"],
                        arm["summary"],
                        arm.get("comparison"),
                    ]
                ),
                flush=True,
            )
    finally:
        result["restored"] = switch(args, original[0]["policy"])
        save()
    result["shortlist"] = shortlist(result["arms"])
    result["screen_complete"] = True
    save()
    print(json.dumps(result["shortlist"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--ranks", required=True, type=int)
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--p-metrics", help="isolated P /metrics URL")
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--prefix", type=int, default=32768)
    ap.add_argument(
        "--trace", type=Path, help="JSON array of [prefix, delta] length pairs"
    )
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--output", type=int, default=512)
    ap.add_argument(
        "--settle",
        type=float,
        default=0,
        help="seconds after priming for asynchronous Store publication",
    )
    ap.add_argument(
        "--fixed",
        action="store_true",
        help="synthetic length-only, no answer validation",
    )
    ap.add_argument(
        "--shared-prefix",
        action="store_true",
        help="prime once, vary first suffix token",
    )
    ap.add_argument("policies", nargs="+")
    args = ap.parse_args()
    args.url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    args.key = args.key_file.read_text().strip()
    if (
        not (
            1 <= args.concurrency <= 300
            and args.key
            and 1 <= args.output <= 4096
            and 0 <= args.settle <= 60
            and len(args.policies) <= 26
        )
        or "rollback" in args.policies
    ):
        ap.error("invalid benchmark arguments")
    plans = (
        json.loads(args.trace.read_text())
        if args.trace
        else [[args.prefix, 1024 * (i % 3 + 1)] for i in range(args.concurrency)]
    )
    if not args.concurrency <= len(plans) <= 4096 or any(
        type(a) is not int or type(b) is not int or a < 1024 or b < 1 or a + b > 250000
        for a, b in plans
    ):
        ap.error("invalid replay lengths")
    run(args, plans)


if __name__ == "__main__":
    main()
