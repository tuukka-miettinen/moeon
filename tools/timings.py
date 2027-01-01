#!/usr/bin/env python3
"""Summarize moeon server stderr produced with MOEON_TRACE=1."""
import argparse
import collections
import json
import math
import sys


def add(counter, data):
    if not isinstance(data, dict):
        raise ValueError("expected an object with named counters")
    for name, value in data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"non-numeric counter {name}")
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"out-of-range counter {name}")
        counter[name] += value


def millis(counters):
    return {k: round(v / 1000, 4) for k, v in counters.most_common()}


def summarize(lines, low, high):
    """Keep host and HIP clocks separate. Select by target batch size."""
    sizes = collections.Counter()
    host = collections.Counter()
    device = collections.Counter()
    traffic = collections.Counter()
    pending = None
    times = collections.Counter()
    verified = seen = 0
    drafts = collections.Counter()
    draft_steps = 0
    for number, line in enumerate(lines, 1):
        if not line.startswith(("host target ", "trace target ", "trace draft ")):
            continue
        try:
            kind, graph, width, body = line.split(maxsplit=3)
            rows = int(width)
            record = json.loads(body)
            if rows < 1 or not isinstance(record, dict):
                raise ValueError("invalid batch")
            if graph == "draft":
                draft_steps += 1
                add(drafts, record)
                continue
            if kind == "host":
                if pending is not None:
                    raise ValueError("missing target stream events")
                pending = (rows, record)
                continue
            if not pending or pending[0] != rows:
                raise ValueError("missing or mismatched host record")
            _, cpu = pending
            pending = None
            seen += 1
            if rows < low or rows > high:
                continue
            sizes[rows] += 1
            add(device, record)
            add(host, cpu["host_us"])
            add(times, {k: cpu[k] for k in ("elapsed_us", "paused_us")})
            if not isinstance(cpu["verify"], bool):
                raise ValueError("invalid verification flag")
            verified += int(cpu["verify"])
            add(traffic, {k: cpu.get(k, 0) for k in (
                "up_only_copied", "down_only_copied", "compact_copies")})
            add(traffic, {k: cpu[k] for k in (
                "routed", "resident", "cpu_jobs", "promotions", "pairs_copied", "expert_bytes")})
        except (KeyError, ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"trace line {number} — {error}") from error
    if pending is not None:
        raise ValueError("incomplete final target record")
    if not sizes:
        raise ValueError("no complete target passes in the selected range")
    return dict(target_passes=sum(sizes.values()), verification_passes=verified,
                target_rows=sum(n * count for n, count in sizes.items()),
                size_histogram=dict(sorted(sizes.items())), traffic=dict(traffic),
                elapsed_target_ms=round(times["elapsed_us"] / 1000, 4),
                cooling_target_ms=round(times["paused_us"] / 1000, 4),
                host_intervals_ms=millis(host), gpu_intervals_ms=millis(device),
                full_log=dict(target_passes=seen, draft_passes=draft_steps,
                              draft_intervals_ms=millis(drafts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", default="-", help="server stderr (default stdin)")
    parser.add_argument("--min-rows", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=16384)
    args = parser.parse_args()
    if not 1 <= args.min_rows <= args.max_rows <= 16384:
        parser.error("require 1 <= min-rows <= max-rows <= 16384")
    try:
        if args.log == "-":
            report = summarize(sys.stdin, args.min_rows, args.max_rows)
        else:
            with open(args.log, encoding="utf-8") as log:
                report = summarize(log, args.min_rows, args.max_rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
