#!/usr/bin/env python3
"""Replay two synthetic programming sessions with a failed test and retry.

All tool results are fixtures. The model never touches a file or runs a
command. Check every call before supplying its result. Only metrics and
checks go to stdout.
"""
import argparse
import concurrent.futures
import json
import secrets
import statistics
import threading
import time

from agents import complete
from replay import get, idle


def tool(name, description, *fields):
    properties = {k: {"type": "string"} for k in fields}
    return dict(type="function", function=dict(
        name=name, description=description,
        parameters=dict(type="object", required=list(fields), properties=properties,
                        additionalProperties=False)))


def play(args, lane, marker, gate):
    escaped = lane % 2 == 1
    read, edit, shell = ("read_file", "patch", "terminal") if escaped else ("read", "edit", "bash")
    before, after = ("old_string", "new_string") if escaped else ("oldText", "newText")
    tools = [
        tool(read, "Read the entire file from the project.", "path"),
        tool(edit, "Replace one exact substring with the new text in an existing file.",
             "path", before, after),
        tool(shell, "Run a command in the project directory.", "command"),
    ]
    name = f"config_{lane}.py"
    command = f"pytest -q test_config_{lane}.py"
    stamp = f"PASS-{marker}-{lane}"
    instruction = (
        f"Ticket {marker}-{lane}. Work in {name}. Call {read} to read it first. "
        f"Use {edit} to replace exactly the text RETRIES = 1 with RETRIES = 2. "
        f"Then run exactly {command} with {shell}. If the test fails, apply the exact "
        "replacement given by the failure and rerun the same command. "
        "Use one tool per turn. After the test passes, reply with only the verification "
        "code from the test output. Do not include an explanation.")
    history = [dict(role="user", content=instruction)]
    code = [f"QUEUE_{i} = {i % 7}" for i in range(args.rows)]
    code.insert(args.rows // 2, "RETRIES = 1")

    def change(old, new):
        return dict(path=name, **{before: f"RETRIES = {old}", after: f"RETRIES = {new}"})

    test = {"command": command}
    script = [
        ("read", read, dict(path=name), "\n".join(code)),
        ("edit", edit, change(1, 2), "Replaced one occurrence. RETRIES = 2"),
        ("test", shell, test, "FAILED. Expected 3 attempts. Replace exactly RETRIES = 2 with RETRIES = 3 and rerun the test."),
        ("fix", edit, change(2, 3), "Replaced one occurrence. RETRIES = 3"),
        ("retry", shell, test, f"1 passed. Verification code {stamp}"),
        ("answer", None, None, None),
    ]
    trials = []
    gate.wait(timeout=30)
    start = time.monotonic()
    for phase, expected, params, result in script:
        options = dict(messages=history, tools=tools, parallel_tool_calls=False,
                       moeon_speculation=not args.target_only)
        if args.named and expected:
            options["tool_choice"] = dict(type="function", function={"name": expected})
        reply, stats = complete(args.base, **options)
        calls = reply.get("tool_calls", [])
        correct = False
        if expected and len(calls) == 1 and stats["finish"] == "tool_calls":
            fn = calls[0]["function"]
            correct = (fn["name"] == expected and json.loads(fn["arguments"]) == params)
        elif not expected:
            correct = (not calls and stats["finish"] == "stop" and reply["content"].strip() == stamp)
        trials.append(dict(phase=phase, correct=correct, **stats))
        if not (correct and expected):
            break
        if escaped:
            result = json.dumps({"output" if expected == shell else "content": result})
        history.extend([reply, dict(role="tool", tool_call_id=calls[0]["id"], content=result)])
    return dict(style="escaped" if escaped else "plain", lane=lane,
                correct=len(trials) == len(script) and all(t["correct"] for t in trials),
                seconds=time.monotonic()-start, turns=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--clients", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--marker", type=int, default=secrets.randbelow(900000))
    parser.add_argument("--named", action="store_true", help="force the expected function name")
    parser.add_argument("--target-only", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.rows <= 8192 and 1 <= args.rounds <= 100 and 0 <= args.marker <= 999900):
        parser.error("check the row count, marker and rounds")
    health = get(args.base, "/health")
    if health.get("engine") != "moeon":
        parser.error("expected a moeon endpoint")
    data = []
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        for i in range(args.rounds):
            marker = args.marker + i
            gate = threading.Barrier(args.clients)
            before = idle(args.base)
            start = time.monotonic()
            results = list(pool.map(lambda j: play(args, j, marker, gate), range(args.clients)))
            elapsed = time.monotonic()-start
            after = idle(args.base)
            turns = [t for r in results for t in r["turns"]]
            total = sum(t["cache_n"]+t["prompt_n"] for t in turns)
            cached = sum(t["cache_n"] for t in turns)
            data.append(dict(marker=marker, seconds=elapsed,
                             successful=sum(r["correct"] for r in results), trials=results,
                             cached_fraction=cached / total if total else 0,
                             passes=after["passes"]-before["passes"],
                             pause_s=after["thermal_pause_s"]-before["thermal_pause_s"],
                             peak_rpm=after["peak_fan_rpm"], sensors=after["sensors"]))
    print(json.dumps(dict(clients=args.clients, rows=args.rows, named=args.named,
                          target_only=args.target_only, rounds=data,
                          median_s=statistics.median(r["seconds"] for r in data)), indent=2))
    if any(r["successful"] < args.clients for r in data):
        raise SystemExit("workflow check failed")


if __name__ == "__main__":
    main()
