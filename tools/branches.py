#!/usr/bin/env python3
"""Extend cached job logs concurrently and check that each branch answers its own question.

Use an idle server with prefix caching. No generated text or log content is saved.
"""
import argparse
import concurrent.futures
import copy
import json
import secrets
import threading
import time

from agents import complete
from interleave import check_history, log_prompt, prime
from replay import get, idle


def branch(args, prefix, code, barrier, lane):
    tag = chr(ord("A") + lane)
    prompt = (prefix + f"\nOutput only the uppercase letter {tag}, a hyphen and "
              "the six-digit build approval code.")
    barrier.wait(30)
    msg, timing = complete(args.base, messages=[dict(role="user", content=prompt)],
                           reasoning_effort="none", max_tokens=32, seed=1,
                           timeout=14400 if args.length >= 262144 else 600)
    # A peer or a previous run can also have cached the new question.
    # --length counts the old question. We reserve 32 tokens for the
    # replacement's extra words in addition to the 32-token reply.
    check_history(args.history, timing["cache_n"], through=args.length + 32)
    shared = timing.get("shared_n", 0)
    if not 0 <= shared < max(1, timing["prompt_n"]):
        raise RuntimeError("shared prefill must leave each branch its own prediction row")
    correct = timing["finish"] == "stop" and msg["content"].strip() == f"{tag}-{code}"
    return dict(branch=tag, correct=correct, **timing)


def check(args):
    logs, histories = [], []
    for group in range(args.histories):
        log = copy.copy(args)
        log.marker = (args.marker + group) % 1000000
        histories.append(prime(log, reuse=args.reuse_history))
        messages, code = log_prompt(log.marker, args.length, args.history)
        logs.append((messages[0]["content"].rsplit("\n", 1)[0], code))
    barrier = threading.Barrier(args.clients)
    before = idle(args.base)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        jobs = [pool.submit(branch, args, *logs[lane % len(logs)], barrier, lane)
                for lane in range(args.clients)]
        replies = [dict(job.result(), history_id=i % len(logs)) for i, job in enumerate(jobs)]
    elapsed = time.monotonic() - start
    after = idle(args.base)
    counters = ("passes", "thermal_pause_s", "kv_spill_written_bytes", "kv_staged_bytes")
    changes = {key: after[key] - before[key] for key in counters}
    return dict(marker=args.marker, history=histories[0], other_histories=histories[1:],
                replies=replies, elapsed_s=elapsed,
                kv_spill_bytes=after["kv_spill_bytes"], kv_index_bytes=after["kv_index_bytes"],
                **changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--marker", type=int)
    parser.add_argument("--history", type=int, default=65536)
    parser.add_argument("--reuse-history", action="store_true",
                        help="require the specified --history and --marker to be cached already")
    parser.add_argument("--length", type=int, default=65792,
                        help="extended log length including the original question before replacement")
    parser.add_argument("--clients", type=int, default=4, choices=range(2, 9))
    parser.add_argument("--histories", type=int, default=1,
                        help="distribute clients round-robin across logs with successive markers")
    args = parser.parse_args()
    if not 1 <= args.histories <= args.clients:
        parser.error("use between one history and one per client")
    if args.marker is None:
        if args.reuse_history:
            parser.error("--reuse-history requires the original --marker")
        args.marker = secrets.randbelow(900000)
    health = get(args.base, "/health")
    if health.get("engine") != "moeon" or health["slots"] < args.clients:
        parser.error("use a moeon endpoint with one slot per client")
    if not (0 <= args.marker <= 999999 and 1024 <= args.history < args.length <= health["max_ctx"] - 64):
        parser.error("check marker, history and length, leaving 64 tokens for the new question and answer")
    report = check(args)
    print(json.dumps(report, indent=2))
    if not all(row["correct"] for row in report["replies"]):
        raise SystemExit("one or more branches gave an incorrect or incomplete reply")


if __name__ == "__main__":
    main()
