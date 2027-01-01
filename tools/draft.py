#!/usr/bin/env python3
"""Compare automatic and fixed neural draft lengths on cached coding prompts.

Runs against an idle chat server. Source lookup is disabled so that only MTP
can propose tokens. No generated text is saved or executed.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request

from interleave import log_prompt
from replay import idle, prompt

PROMPTS = {
    "rust": "Write a Rust function for merging two sorted slices. "
            "Include example calls and edge case tests.",
    "python": "Implement the equivalent of tail -n 50 for a Python binary file handle. "
              "It must handle CRLF and multi-byte characters. Include tests with no external packages.",
    "review": "This Python reimplementation of a bounded job queue can deadlock. "
              "Review it for concurrency bugs, explain the two worst failures and propose an exact patch. "
              "Include a regression test.\n\ndef worker(queue, fn):\n    while True:\n"
              "        item = queue.get()\n        if item is None:\n            return\n"
              "        fn(item)\n        queue.task_done()",
    "json": "Emit exactly one JSON object with an items array of twenty objects. "
            "Each object has id starting at 500, kind set to order, and a label that includes its id. "
            "No explanation, no markdown.",
}
LONG_CASE = "jobs-32k"


def task(case, history=0, marker=418023):
    if history:
        # Share the log fixture and placement of the approval code with
        # context.py. Replace only the final question with a coding task.
        messages, _ = log_prompt(marker, history)
        log = messages[0]["content"].rsplit("\n", 1)[0]
        return log + "\n" + PROMPTS[case]
    if case != LONG_CASE:
        return PROMPTS[case]
    # Keep the header and 1,240 complete rows from the standard 16K
    # fixture. Duplicate the log with lookup disabled to isolate MTP.
    block = "\n".join(prompt("16k", 31214111).splitlines()[:1241]) + "\n"
    return block * 2 + "Write a robust job retriever using Python and include tests. Explain your design."


def complete(base, text, depth, tokens, timeout, *, temperature=0, seed=None):
    request = dict(model="nemochonk", temperature=temperature, reasoning_effort="none",
                   messages=[dict(role="user", content=text)],
                   max_tokens=tokens, moeon_lookup=False)
    if seed is not None:
        request["seed"] = seed
    if depth != "auto":
        request["moeon_mtp_depth"] = int(depth)
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions", json.dumps(request).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    choice = result["choices"][0]
    payload = json.dumps(choice, ensure_ascii=False, sort_keys=True).encode()
    return result["timings"], hashlib.sha256(payload).hexdigest()


def check_drafting(depth, size, passes, spec, *, allow_skip=False, adaptive=True):
    """Check a cached turn with source lookup disabled."""
    if depth == "auto":
        limit = 4 if adaptive else 2
    else:
        limit = int(depth)
    proposed, accepted = spec["mtp_proposed"], spec["mtp_accepted"]
    if (proposed, accepted) != (spec["proposed"], spec["accepted"]):
        raise RuntimeError("unexpected source proposals during a neural draft test")
    if not (0 <= accepted <= proposed and 0 <= spec["passes"] <= passes
            and spec["passes"] <= proposed <= spec["passes"] * limit):
        raise RuntimeError(f"inconsistent draft counters at depth {depth} ({spec})")
    # The cache supplied the first token. Each target pass contributes
    # one new token plus exactly the guesses it accepted.
    if size != passes + accepted:
        raise RuntimeError(f"{size} decode tokens from {passes} passes and {accepted} accepted guesses")
    # A two-token reply can have just one pending row and no space to draft.
    if limit and size > 1 and not proposed and not allow_skip:
        raise RuntimeError(f"no neural proposals at depth {depth}")


def measure(args, case, text, depth, cycle):
    time.sleep(args.pause)
    a = idle(args.base)
    timing, digest = complete(args.base, text, depth, args.tokens, args.timeout,
                              temperature=args.temperature, seed=args.seed)
    b = idle(args.base)
    if not timing["cache_n"] or timing["prompt_n"]:
        raise RuntimeError("expected an exact prompt hit, check --cache-mib and available VRAM")
    if timing["cache_n"] < args.history - 256:
        raise RuntimeError("cached prompt is shorter than the requested log history")
    size = timing["predicted_n"] - 1
    seconds = timing["predicted_ms"] / 1000
    if size < 1 or seconds <= 0:
        raise RuntimeError("need at least two generated tokens")
    spec = {k: v - a["speculation"][k] for k, v in b["speculation"].items()}
    passes = b["passes"] - a["passes"]
    if "speculation" in timing and (timing["speculation"] != spec or timing["decode_passes"] != passes):
        raise RuntimeError("solo reply and server counters disagree")
    adaptive = a.get("mtp_adaptive") and (args.temperature == 0 or args.seed is not None)
    check_drafting(depth, size, passes, spec, adaptive=adaptive)
    return dict(case=case, depth=depth, round=cycle + 1,
                cached=timing["cache_n"], decode_tokens=size, decode_s=seconds,
                decode_tps=size / seconds, cooling_s=b["thermal_pause_s"] - a["thermal_pause_s"],
                kv_spill_bytes=b.get("kv_spill_bytes", 0), kv_index_bytes=b.get("kv_index_bytes", 0),
                passes=passes, verification_passes=spec["passes"], proposed=spec["mtp_proposed"],
                accepted=spec["mtp_accepted"], choice_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0,
                        help="sample at this temperature instead of greedy decoding")
    parser.add_argument("--seed", type=int,
                        help="explicit seed for repeatable sampling with GPU-only experts")
    parser.add_argument("--history", type=int, default=0,
                        help="replace the last question in a context.py log of this many tokens")
    parser.add_argument("--marker", type=int, default=418023,
                        help="log marker for --history, matching context.py or interleave.py")
    parser.add_argument("--pause", type=float, default=2)
    parser.add_argument("--depths", nargs="+", choices=("0", "1", "2", "3", "4", "auto"),
                        default=["0", "2", "auto"])
    parser.add_argument("--cases", nargs="+", choices=(*PROMPTS, LONG_CASE), default=list(PROMPTS),
                        help="jobs-32k is opt-in and needs room for a 32,279-token prefix")
    args = parser.parse_args()
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    if args.seed is not None and not -(1 << 63) <= args.seed < (1 << 63):
        parser.error("--seed must be a signed 64-bit integer")
    if args.tokens < 2 or args.rounds < 1 or args.pause < 0 or not math.isfinite(args.pause):
        parser.error("use at least two tokens, one round and a finite nonnegative pause")
    if len(set(args.depths)) != len(args.depths) or len(set(args.cases)) != len(args.cases):
        parser.error("use each depth and case only once")
    if args.history and not 256 <= args.history <= 1048576:
        parser.error("--history must be zero or between 256 and 1048576 tokens")
    if args.history and LONG_CASE in args.cases:
        parser.error("jobs-32k already contains a log, use an ordinary case with --history")
    if not 0 <= args.marker <= 999999:
        parser.error("--marker must be in 0..999999")
    args.timeout = 14400 if args.history >= 262144 else 600
    info = idle(args.base)
    if not info.get("mtp"):
        parser.error("this test requires a server with MOEON_MTP enabled")
    rows = []
    for i, case in enumerate(args.cases):
        text = task(case, args.history, args.marker)
        complete(args.base, text, "0", 1, args.timeout, temperature=args.temperature, seed=args.seed)
        # Rotate across tasks and reverse each second round. The same
        # prompt stays hot throughout each block of comparisons.
        pivot = i % len(args.depths)
        order = args.depths[pivot:] + args.depths[:pivot]
        for cycle in range(args.rounds):
            for depth in (order if cycle % 2 == 0 else order[::-1]):
                row = measure(args, case, text, depth, cycle)
                print(case, depth, f"{row['decode_tps']:.1f} tok/s", file=sys.stderr)
                rows.append(row)
    summary = {}
    for depth in args.depths:
        group = [r for r in rows if r["depth"] == depth]
        totals = {k: sum(row[k] for row in group) for k in (
            "decode_tokens", "decode_s", "passes", "verification_passes", "proposed", "accepted", "cooling_s")}
        summary[depth] = dict(totals, decode_tps=totals["decode_tokens"] / totals["decode_s"])
    end = idle(args.base)
    distinct = {case: len({r["choice_sha256"] for r in rows if r["case"] == case})
                for case in args.cases}
    print(json.dumps(dict(draft_vocab=info["mtp_vocab"], automatic=end.get("mtp_adaptive"),
                          temperature=args.temperature, seed=args.seed,
                          history=args.history, marker=args.marker if args.history else None,
                          summary=summary, distinct_choices=distinct, trials=rows,
                          peak_fan_rpm=end["peak_fan_rpm"], sensors=end["sensors"],
                          cpu=end.get("cpu_sensor")), indent=2))
    if any(n != 1 for n in distinct.values()):
        sys.exit("response or finish reason differed, inspect distinct_choices")


if __name__ == "__main__":
    main()
