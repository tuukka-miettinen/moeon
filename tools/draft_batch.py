#!/usr/bin/env python3
"""Exercise mixed draft depths on simultaneous coding requests to an idle server.

Disable source lookup, warm each exact prompt and compare against a solo
depth-zero completion. Keep only hashes, accounting and timing data.
"""
import argparse
import concurrent.futures
import json
import threading
import time

from draft import PROMPTS, check_drafting, complete, task
from replay import idle


def check_batch(before, after, replies):
    """Count verified proposals per request, and target batches once on the server."""
    clients = len(replies)
    if after["requests"] - before["requests"] != clients:
        raise RuntimeError("run against an idle server without other clients")
    steps = after["passes"] - before["passes"]
    passes = [row["decode_passes"] for row in replies]
    if not max(passes) <= steps < sum(passes):
        raise RuntimeError("no overlapping decode passes or inconsistent batch accounting")
    total = {k: v - before["speculation"][k] for k, v in after["speculation"].items()}
    checks = [row["speculation"]["passes"] for row in replies]
    if not max(checks) <= total["passes"] <= min(steps, sum(checks)):
        raise RuntimeError("inconsistent number of verification batches")
    for key in ("proposed", "accepted", "mtp_proposed", "mtp_accepted"):
        if total[key] != sum(row["speculation"][key] for row in replies):
            raise RuntimeError(f"server and request counters disagree for {key}")
    return dict(passes=steps, speculation=total, max_packed=after["max_packed"],
                cooling_s=after["thermal_pause_s"] - before["thermal_pause_s"])


def measure(args, texts, expected, cycle):
    barrier = threading.Barrier(args.clients)
    depths = args.depths[cycle % len(args.depths):] + args.depths[:cycle % len(args.depths)]

    def respond(i):
        case = args.cases[i % len(args.cases)]
        depth = depths[i % len(depths)]
        barrier.wait(30)
        timing, digest = complete(args.base, texts[case], depth, args.tokens, args.timeout)
        if timing["prompt_n"] or not timing["cache_n"]:
            raise RuntimeError(
                f"{case} at depth {depth} needed an exact cache hit, got "
                f"{timing['cache_n']} cached and {timing['prompt_n']} fresh tokens. "
                "Run this check on a fresh server or increase --cache-mib.")
        if "speculation" not in timing or "decode_passes" not in timing:
            raise RuntimeError("server does not provide per-request draft counters")
        size = timing["predicted_n"] - 1
        check_drafting(depth, size, timing["decode_passes"], timing["speculation"],
                       allow_skip=depth == "auto" and args.clients > 2)
        return dict(case=case, depth=depth, choice_sha256=digest, matches=digest == expected[case],
                    **timing)

    before = idle(args.base)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        replies = list(pool.map(respond, range(args.clients)))
    elapsed = time.monotonic() - start
    counters = check_batch(before, idle(args.base), replies)
    return dict(elapsed_s=elapsed, replies=replies, **counters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--clients", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--depths", nargs="+", choices=("0", "1", "2", "3", "4", "auto"),
                        default=["0", "2", "auto", "3", "4", "1", "auto", "0"])
    parser.add_argument("--cases", nargs="+", choices=list(PROMPTS), default=list(PROMPTS))
    parser.add_argument("--history", type=int, default=0)
    parser.add_argument("--marker", type=int, default=418023)
    args = parser.parse_args()
    if args.tokens < 8 or args.rounds < 1:
        parser.error("use at least eight tokens and one round")
    if not (0 <= args.marker <= 999999 and (not args.history or 256 <= args.history <= 1048576)):
        parser.error("check marker and history")
    info = idle(args.base)
    if not info.get("mtp") or info["slots"] < args.clients:
        parser.error("use a server with MOEON_MTP and one slot per client")
    args.timeout = 14400 if args.history >= 262144 else 600
    texts = {case: task(case, args.history, args.marker) for case in args.cases[:args.clients]}
    expected = {}
    for case, text in texts.items():
        complete(args.base, text, "0", 1, args.timeout)
        _, expected[case] = complete(args.base, text, "0", args.tokens, args.timeout)
    trials = [measure(args, texts, expected, i) for i in range(args.rounds)]
    print(json.dumps(dict(clients=args.clients, history=args.history, solo_sha256=expected,
                          trials=trials), indent=2))
    if not all(row["matches"] for trial in trials for row in trial["replies"]):
        raise SystemExit("response or finish reason differed from a solo reply")


if __name__ == "__main__":
    main()
