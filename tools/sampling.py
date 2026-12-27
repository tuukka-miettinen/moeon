#!/usr/bin/env python3
"""Measure seeded sampling on coding prompts and compare two builds.

The report contains timing, token counts and hashes. The tool discards
generated messages without executing them. Use the same options for both
builds. Runs include both the initial request and repeated prefixes.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

from draft import PROMPTS
from replay import get, idle, per_second


CASES = ((1.0, 47), (0.6, 69), (1.3, 137))


def measure(base, case, temp, seed, tokens, trial):
    request = dict(model="nemochonk", temperature=temp, seed=seed, reasoning_effort="none",
                   messages=[dict(role="user", content=PROMPTS[case])],
                   max_tokens=tokens, moeon_lookup=False)
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions", json.dumps(request).encode(),
        {"Content-Type": "application/json"})
    before = idle(base)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    wall = time.monotonic() - start
    after = idle(base)
    if after["requests"] != before["requests"] + 1:
        raise RuntimeError("another request reached the server during the measurement")
    msg = result["choices"][0]["message"]
    digest = hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest()
    stats = result["timings"]
    n = result["usage"]["completion_tokens"]
    if n != stats["predicted_n"] or not 1 <= n <= tokens:
        raise ValueError("unexpected completion token count")
    return dict(trial=trial, prompt=case, temperature=temp, seed=seed, output_tokens=n,
                message_sha256=digest, wall=wall, prompt_n=stats["prompt_n"],
                cache_n=stats["cache_n"], predicted_ms=stats["predicted_ms"],
                prompt_ms=stats["prompt_ms"], queue_ms=stats["queue_ms"],
                cooling_s=after["thermal_pause_s"] - before["thermal_pause_s"])


def summarize(rows):
    groups = []
    for temp in sorted({r["temperature"] for r in rows}):
        selected = [r for r in rows if r["temperature"] == temp]
        decoded = sum(r["output_tokens"] - 1 for r in selected)
        ms = sum(r["predicted_ms"] for r in selected)
        groups.append(dict(temperature=temp, requests=len(selected),
                           decode_tok_s=per_second(decoded, ms),
                           wall_s=sum(r["wall"] for r in selected),
                           cooling_s=sum(r["cooling_s"] for r in selected)))
    return groups


def compare(rows, old):
    def key(r):
        return r["trial"], r["prompt"], r["temperature"], r["seed"]

    if sorted(map(key, rows)) != sorted(map(key, old)):
        raise ValueError("the two runs cover different prompts, trials or seeds")
    expected = {key(r): r for r in old}
    if len(expected) != len(old):
        raise ValueError("duplicate trial")
    changed = []
    for r in rows:
        other = expected[key(r)]
        if (r["message_sha256"] != other["message_sha256"]
                or r["output_tokens"] != other["output_tokens"]):
            changed.append(key(r))
    return dict(matches=len(rows) - len(changed), total=len(rows), changed=changed,
                previous=summarize(old))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--pause", type=float, default=5)
    parser.add_argument("--compare", type=Path, help="previous sampling.py JSON report")
    args = parser.parse_args()
    if not (1 <= args.rounds <= 100 and 2 <= args.tokens <= 8192
            and math.isfinite(args.pause) and args.pause >= 0):
        parser.error("check rounds, token limit and pause duration")
    options = dict(rounds=args.rounds, tokens=args.tokens, pause=args.pause)
    old = None
    if args.compare:
        old = json.loads(args.compare.read_text())
        if not isinstance(old, dict) or old.get("options") != options or not isinstance(old.get("measurements"), list):
            parser.error("use the same options as the previous sampling.py report")
    health = get(args.base, "/health")
    if health.get("engine") != "moeon":
        parser.error("expected a moeon endpoint")
    rows = []
    for trial in range(1, args.rounds + 1):
        for prompt in ("review", "rust"):
            for temp, seed in CASES:
                if rows:
                    time.sleep(args.pause)
                rows.append(measure(args.base, prompt, temp, seed, args.tokens, trial))
    out = dict(engine=health, options=options, summary=summarize(rows), measurements=rows)
    if old is not None:
        out["comparison"] = compare(rows, old["measurements"])
    json.dump(out, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
