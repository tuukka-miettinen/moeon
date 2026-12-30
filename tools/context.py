#!/usr/bin/env python3
"""Check one synthetic passcode at a chosen depth in a long job log."""
import argparse
import json
import secrets
import sys
import time

from agents import complete
from replay import get, idle, per_second


def fixture(marker, rows, pad, percent, *, prefix_rows=None):
    """Keep the one approval code in the same row when extending a prefix."""
    lines = [f"job {i:06d} queue {i % 5} state ready runtime {i % 100:02d}\n" for i in range(rows)]
    answer = f"{(marker * 1777) % 900000 + 100000:06d}"
    start = rows if prefix_rows is None else prefix_rows
    lines.insert(start * percent // 100, f"build approval code = {answer}\n")
    prompt = (f"Run {marker:06d}\n" + "".join(lines) + " ok" * pad +
              "\nWhich six digits are the build approval code? Output only the six digits.")
    return [dict(role="user", content=prompt)], answer


def edited_question(messages):
    prompt = messages[0]["content"].rsplit("\n", 1)[0]
    prompt += "\nOutput only the word PASS, a hyphen and the six-digit build approval code."
    return [dict(role="user", content=prompt)]


def check(args, length, marker):
    # With the current template each complete log row is 13 tokens.
    # Keep one or more pad tokens to separate the two trailing newlines.
    rows = (length - 35) // 13
    pad = length - 34 - 13 * rows
    messages, answer = fixture(marker, rows, pad, args.percent)
    before = idle(args.base)
    # A full window can take more than ten minutes before the first
    # event. The edited prompt may also be cold if the cache is small.
    timeout = 14400 if length >= 262144 else 600
    msg, stats = complete(args.base, messages=messages, reasoning_effort="none", timeout=timeout)
    edit = None
    if args.edit:
        revised, timing = complete(args.base, messages=edited_question(messages),
                                   reasoning_effort="none", timeout=timeout)
        edit = dict(timing=timing, correct=revised["content"].strip() == "PASS-" + answer
                    and timing["finish"] == "stop", reused=timing["cache_n"] > 0)
    after = idle(args.base)
    actual = stats["cache_n"] + stats["prompt_n"]
    initial = msg["content"].strip() == answer and stats["finish"] == "stop"
    correct = initial and actual == length
    if edit:
        correct = correct and edit["correct"] and edit["reused"]
    print(f"{actual} tokens, first visible {stats['first_visible_ms']:.0f} ms, "
          f"match {correct}", file=sys.stderr, flush=True)
    return dict(target=length, actual=actual, marker=marker, percent=args.percent,
                initial_correct=initial, correct=correct, timing=stats, edit=edit,
                prefill_tps=per_second(stats["prompt_n"], stats["prompt_ms"]),
                pause_s=after["thermal_pause_s"]-before["thermal_pause_s"],
                passes=after["passes"]-before["passes"], peak_rpm=after["peak_fan_rpm"],
                sensors=after["sensors"], cpu=after.get("cpu_sensor"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 32768, 64512])
    parser.add_argument("--edit", action="store_true", help="change the last line and require a cache hit")
    parser.add_argument("--percent", type=int, choices=range(101), metavar="N", default=5)
    parser.add_argument("--marker", type=int, default=secrets.randbelow(900000))
    args = parser.parse_args()
    health = get(args.base, "/health")
    if health.get("engine") != "moeon":
        parser.error("expected a moeon endpoint")
    if not 0 <= args.marker <= 999999 - len(args.lengths):
        parser.error("use a marker of at most six digits")
    if any(n < 128 or n + 128 > health["max_ctx"] for n in args.lengths):
        parser.error("lengths must fit the server context with 128 tokens left")
    data = []
    for i, length in enumerate(args.lengths):
        if i:
            time.sleep(3)
        data.append(check(args, length, args.marker + i))
    print(json.dumps(data, indent=2))
    if not all(r["correct"] for r in data):
        raise SystemExit("retrieval check failed")


if __name__ == "__main__":
    main()
