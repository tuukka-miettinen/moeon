#!/usr/bin/env python3
"""Alternate unrelated histories, repeat each prompt, then edit its last line."""
import argparse
import json
import secrets
import statistics
import sys
import time

from agents import complete
from context import fixture
from replay import get, idle


def run(args):
    base = args.base
    length = args.length
    rows = (length - 35) // 13
    pad = length - 34 - 13 * rows
    tasks = [fixture(args.marker + i, rows, pad, 5) for i in range(args.sessions)]
    result = []
    initial = idle(base)
    for phase in ("first", "repeat", "edit"):
        if result:
            time.sleep(2)
        samples = []
        start = idle(base)
        for i, (messages, answer) in enumerate(tasks):
            if phase == "edit":
                prompt = messages[0]["content"].rsplit("\n", 1)[0]
                prompt += "\nOutput only the word PASS, a hyphen and the six-digit build approval code."
                messages = [dict(role="user", content=prompt)]
                answer = "PASS-" + answer
            message, t = complete(base, messages=messages, reasoning_effort="none")
            correct = message["content"].strip() == answer and t["finish"] == "stop"
            samples.append(dict(session=i, correct=correct, **t))
            print(f"{phase} {i} {t['cache_n']} reused {t['first_visible_ms']:.0f} ms "
                  f"correct {correct}", file=sys.stderr, flush=True)
        end = idle(base)
        result.append(dict(
            phase=phase, samples=samples,
            correct=sum(s["correct"] for s in samples),
            reused=sum(s["cache_n"] for s in samples),
            median_first_ms=statistics.median(s["first_visible_ms"] for s in samples),
            total_ms=sum(s["turn_ms"] for s in samples),
            host_hits=end.get("host_prefix_hits", 0) - start.get("host_prefix_hits", 0),
            host_bytes=end.get("host_prefix_bytes", 0),
            device_bytes=end["prefix_cache_bytes"],
            pause_s=end["thermal_pause_s"] - start["thermal_pause_s"]))
    return dict(marker=args.marker, length=length, sessions=args.sessions,
                results=result, sensors=end["sensors"], peak_rpm=end["peak_fan_rpm"],
                requests=end["requests"] - initial["requests"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--marker", type=int, default=secrets.randbelow(900000))
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--require-host", action="store_true", help="require at least one RAM hit")
    args = parser.parse_args()
    info = get(args.base, "/health")
    if info.get("engine") != "moeon":
        parser.error("expected a moeon endpoint")
    if not 1 <= args.sessions <= 64 or not 0 <= args.marker <= 999999 - args.sessions:
        parser.error("use 1 to 64 sessions and markers with at most six digits")
    if not 1024 <= args.length <= info["max_ctx"] - 128:
        parser.error("length must be at least 1024 and fit with 128 tokens left")
    data = run(args)
    print(json.dumps(data, indent=2))
    if any(row["correct"] != args.sessions for row in data["results"]):
        raise SystemExit("incorrect answer")
    if args.require_host and not any(row["host_hits"] for row in data["results"]):
        raise SystemExit("no host hit, check the two cache budgets")


if __name__ == "__main__":
    main()
