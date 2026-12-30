#!/usr/bin/env python3
"""Measure a synthetic read / tool result / answer loop against a running moeon.
No filesystem tools are executed. Output contains measurements and checks only.
"""
import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read the specified file and return its text.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"], "additionalProperties": False}}}
]


def complete(base, *, timeout=600, max_tokens=128, **body):
    payload = dict(model="nemochonk", stream=True, stream_options={"include_usage": True},
                   temperature=0, max_tokens=max_tokens, **body)
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions", json.dumps(payload).encode(),
        {"Content-Type": "application/json"})
    start, first = time.perf_counter(), None
    content, calls = [], []
    finish, usage, timings = None, None, None
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            timings = event.get("timings") or timings
            usage = event.get("usage") or usage
            for part in event["choices"]:
                delta = part["delta"]
                if delta.get("content") or delta.get("tool_calls"):
                    first = first or time.perf_counter()
                content.append(delta.get("content") or "")
                for c in delta.get("tool_calls", []):
                    c.pop("index", None)
                    calls.append(c)
                finish = part.get("finish_reason") or finish
    if not (first and done and timings and usage and finish):
        raise RuntimeError("incomplete stream")
    message = dict(role="assistant", content="".join(content))
    if calls:
        message.update(tool_calls=calls)
    ms = timings["predicted_ms"]
    metric = dict(first_visible_ms=1000 * (first - start),
                  turn_ms=1000 * (time.perf_counter() - start),
                  finish=finish, **timings)
    if ms and timings["predicted_n"] > 1:
        metric["decode_tps"] = (timings["predicted_n"] - 1) * 1000 / ms
    return message, metric


def run(base, lane, marker, rows):
    name = f"src/mod_{lane}.rs"
    stamp = f"CHECK-{1000 + lane}"
    question = (f"Task {marker}-{lane}. Call read_file on {name}. "
                "Then return only the string assigned to CHECK_ID, without quotes.")
    history = [dict(role="user", content=question)]
    reply, call = complete(base, messages=history, tools=TOOLS, parallel_tool_calls=False)
    calls = reply.get("tool_calls", [])
    if len(calls) != 1 or call["finish"] != "tool_calls":
        raise RuntimeError(f"lane {lane} did not issue one tool call")
    fn = calls[0]["function"]
    if fn["name"] != "read_file" or json.loads(fn["arguments"]) != {"path": name}:
        raise RuntimeError(f"lane {lane} produced a different name or arguments")
    lines = [f"fn value_{i}() -> u32 {{ {i} }}" for i in range(rows)]
    lines.insert(rows // 2, f'const CHECK_ID: &str = "{stamp}";')
    data = "\n".join(lines)
    if lane % 2:
        data = json.dumps({"content": data}, ensure_ascii=False)
    history += [reply, dict(role="tool", tool_call_id=calls[0]["id"], content=data)]
    answer, resume = complete(base, messages=history, tools=TOOLS, parallel_tool_calls=False)
    ok = answer["content"].strip() == stamp and resume["finish"] == "stop"
    return dict(lane=lane, style="escaped" if lane % 2 else "plain", correct=ok,
                call=call, resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--clients", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--marker", default=str(time.time_ns()))
    args = parser.parse_args()
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        results = list(pool.map(lambda i: run(args.base, i, args.marker, args.rows),
                                range(args.clients)))
    report = dict(marker=args.marker, clients=args.clients, rows=args.rows,
                  seconds=time.perf_counter() - start, trials=results,
                  median_resume_ms=statistics.median(r["resume"]["turn_ms"] for r in results))
    print(json.dumps(report, indent=2))
    if not all(r["correct"] for r in results):
        raise SystemExit("answer check failed")


if __name__ == "__main__":
    main()
