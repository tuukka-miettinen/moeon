#!/usr/bin/env python3
"""Measure a streaming reply interrupted by a long prompt or a large image.

Start the background prompt on the first coding text event, or admit the
background work first with --long-first. An optional --history request
warms the log prefix before timing either stream. No tool execution.
"""
import argparse
import concurrent.futures
import hashlib
import json
import secrets
import threading
import time
import urllib.request

from agents import complete
from context import fixture
from replay import get, idle, prompt


def log_prompt(marker, length, history=0):
    rows = (length - 35) // 13
    prefix = (history - 35) // 13 if history else None
    return fixture(marker, rows, length - 34 - rows * 13, 5, prefix_rows=prefix)


def prime(args, *, reuse=False):
    """Create or check a cached log before timed requests begin."""
    messages, answer = log_prompt(args.marker, args.history)
    msg, timing = complete(args.base, messages=messages, reasoning_effort="none", max_tokens=32,
                           timeout=14400 if args.history >= 262144 else 600)
    if timing["cache_n"] + timing["prompt_n"] != args.history:
        raise RuntimeError("unexpected log length, check the template and marker")
    if reuse:
        check_history(args.history, timing["cache_n"])
    elif timing["cache_n"]:
        raise RuntimeError("expected a cold history of the requested size, try a fresh marker")
    if msg["content"].strip() != answer or timing["finish"] != "stop":
        raise RuntimeError("failed to retrieve the approval code before extending the history")
    return timing


def check_history(history, cached, *, through=None):
    # The server retains a page boundary before the last 128 tokens.
    # The new log rows replace the old trailing padding and question.
    limit = history if through is None else through
    if history and not (history - 128) // 256 * 256 <= cached <= limit:
        raise RuntimeError(f"expected a prefix near {history} tokens, got {cached}, check --cache-mib")


def stream(args, started, interactive):
    if interactive:
        messages = [dict(role="user", content=prompt("clients", args.marker, 1))]
        expected = None
    elif args.image:
        from vision import solid, task
        # Vary the pixels so an earlier run normally cannot hit the projection cache.
        blue = (args.marker % 48, args.marker // 48 % 48, 208 + args.marker // 2304 % 48)
        messages = [dict(role="user", content=task(solid(blue, 1540, 1540)))]
        expected = "blue"
    else:
        messages, expected = log_prompt(args.marker, args.length, args.history)
    body = dict(model="nemochonk", messages=messages, temperature=0, seed=1,
                reasoning_effort="none", priority=1 if interactive else 0,
                max_tokens=args.tokens if interactive else 32, stream=True,
                stream_options={"include_usage": True})
    req = urllib.request.Request(args.base.rstrip("/") + "/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    if args.long_first and interactive:
        # Wait until the worker has admitted the long prompt. Its first
        # streaming text would already be too late to test preemption.
        deadline = time.monotonic() + 120
        while not started.is_set() and time.monotonic() < deadline:
            if any(s["prompt"] == args.length and not s["generated"]
                   for s in get(args.base, "/stats").get("sessions", [])):
                started.set()
                break
            time.sleep(0.01)
        else:
            raise RuntimeError("background prefill was not observed")
    if not args.long_first and not interactive and not started.wait(120):
        raise RuntimeError("no text from interactive request")
    start = time.monotonic()
    stamps, pieces = [], []
    finish = timing = None
    done = False
    with urllib.request.urlopen(req, timeout=14400 if args.length >= 262144 else 600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            timing = event.get("timings") or timing
            for choice in event["choices"]:
                finish = choice.get("finish_reason") or finish
                text = choice["delta"].get("content")
                if text:
                    stamps.append(time.monotonic())
                    if interactive and not args.long_first:
                        started.set()
                    pieces.append(text)
    end = time.monotonic()
    if not (stamps and finish and done and timing):
        raise RuntimeError("incomplete response")
    ordered = sorted((b-a)*1000 for a, b in zip(stamps, stamps[1:]))
    text = "".join(pieces)
    answer = text.strip()
    if args.image and not interactive:
        answer = answer.strip(" .!*").lower()
    return dict(first_ms=(stamps[0]-start)*1000, total_s=end-start, events=len(stamps),
                max_gap_ms=max(ordered, default=None), p95_gap_ms=ordered[(len(ordered)*95-1)//100]
                if ordered else None, sha256=hashlib.sha256(text.encode()).hexdigest(),
                correct=answer == expected if expected else bool(answer),
                finish=finish, timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--marker", type=int)
    background = parser.add_mutually_exclusive_group()
    background.add_argument("--length", type=int, default=8192)
    background.add_argument("--image", action="store_true", help="use a cold full-size PNG with --mmproj")
    parser.add_argument("--history", type=int, default=0,
                        help="warm this many log tokens before testing an extension to --length")
    parser.add_argument("--reuse-history", action="store_true",
                        help="require the specified --history and --marker to be cached already")
    parser.add_argument("--long-first", action="store_true", help="admit the long prompt first")
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    if args.marker is None:
        if args.reuse_history:
            parser.error("--reuse-history requires the original --marker")
        args.marker = secrets.randbelow(900000)
    health = get(args.base, "/health")
    if health.get("engine") != "moeon" or health["slots"] < 2:
        parser.error("use a moeon endpoint with at least two slots")
    if args.image:
        if not health.get("vision"):
            parser.error("--image requires a server with --mmproj")
        # 3,079 embeddings, the image terminator and 17 prompt positions.
        args.length = 3097
    if not (0 <= args.marker <= 999999 and 128 <= args.length <= health["max_ctx"]-32
            and 16 <= args.tokens <= 4096):
        parser.error("check marker, length and tokens")
    if args.history and (args.image or not 1024 <= args.history < args.length):
        parser.error("--history requires a text prompt and 1024 <= history < length")
    if args.reuse_history and not args.history:
        parser.error("--reuse-history requires --history")
    ready = threading.Event()
    history = prime(args, reuse=args.reuse_history) if args.history else None
    before = idle(args.base)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first = pool.submit(stream, args, ready, not args.long_first)
        second = pool.submit(stream, args, ready, args.long_first)
        try:
            a = first.result()
        finally:
            ready.set()
        b = second.result()
        if args.long_first:
            a, b = b, a
    after = idle(args.base)
    projections = after.get("image_projections", 0) - before.get("image_projections", 0)
    print(json.dumps(dict(marker=args.marker, long_first=args.long_first, history=history,
                          image_projections=projections,
                          interleaved_steps=after.get("interleaved_steps", 0)
                          - before.get("interleaved_steps", 0), interactive=a, background=b,
                          pauses_s=after["thermal_pause_s"]-before["thermal_pause_s"],
                          passes=after["passes"]-before["passes"],
                          sensors=after["sensors"], peak_rpm=after["peak_fan_rpm"]), indent=2))
    t = b["timing"]
    check_history(args.history, t["cache_n"])
    if args.image and projections != 1:
        raise SystemExit("expected one new projection, use an idle server and a fresh marker")
    if not (a["correct"] and b["correct"] and t["cache_n"]+t["prompt_n"] == args.length):
        raise SystemExit("response check failed")


if __name__ == "__main__":
    main()
