#!/usr/bin/env python3
"""Compare target-only and speculative decoding on identical cached prompts.
Run on an otherwise idle server with a prefix cache of at least 256 MiB.
"""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request

from agents import TOOLS


def examples():
    code = "\n".join(f"fn add_{i}(x: u32) -> u32 {{ x + {i} }}" for i in range(1, 7))
    question = "Return the following code byte-for-byte, with no prose or fences.\n\n"

    def user(s):
        return dict(role="user", content=s)

    yield "copy", dict(messages=[user(question + code)])
    numbered = "\n".join(f"{i:4}|{line}" for i, line in enumerate(code.splitlines(), 20))
    history = [
        user("Read add.rs and repeat its entire contents, omitting line numbers and fences."),
        dict(role="assistant", content=None, tool_calls=[{
            "id": "call_read", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"add.rs"}'}}]),
        dict(role="tool", tool_call_id="call_read", content=json.dumps({"output": numbered})),
    ]
    yield "escaped", dict(messages=history, tools=TOOLS, tool_choice="none")
    yield "write", dict(messages=[user("Write a Rust function for merging two sorted slices. "
                                       "Include example calls and edge case tests.")])
    yield "sample", dict(messages=[user("Write a Python function to validate a CSV header. "
                                        "Include tests.")], temperature=0.6, top_p=0.93, top_k=40, seed=17)
    yield "call", dict(messages=[user("Open src/event_bus.rs using read_file.")],
                       tools=TOOLS, parallel_tool_calls=False)
    yield "stop", dict(messages=[user(question + code)], stop=["fn add_3"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--mtp-depth", type=int, choices=range(5))
    parser.add_argument("--no-lookup", action="store_true")
    parser.add_argument("--cases", default="copy,escaped,write,sample,call,stop")
    args = parser.parse_args()
    base = args.base.rstrip("/")

    def get_stats():
        # The response may arrive just before the worker publishes its counters.
        for _ in range(100):
            with urllib.request.urlopen(base + "/stats", timeout=10) as response:
                info = json.load(response)
            if info["active"] == 0 and info["queued"] == 0:
                return info
            time.sleep(.01)
        raise RuntimeError("wait for an idle server")

    def complete(payload, spec, limit):
        request = dict(model="nemochonk", temperature=0, seed=1)
        request.update(payload, max_tokens=limit, moeon_speculation=spec)
        request["moeon_lookup"] = not args.no_lookup
        if args.mtp_depth is not None:
            request["moeon_mtp_depth"] = args.mtp_depth
        req = urllib.request.Request(
            base + "/v1/chat/completions", json.dumps(request).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as response:
            data = json.load(response)
        choice = data["choices"][0]
        for c in choice["message"].get("tool_calls", []):
            c.pop("id", None)
        return choice, data["timings"]

    if args.tokens < 2 or args.rounds < 1:
        parser.error("use at least two generated tokens and one round")
    get_stats()
    cases = dict(examples())
    trials = []
    matches = True
    for name in args.cases.split(","):
        body = cases[name]
        # Prime the exact prompt snapshot once for both sides.
        complete(body, False, 1)
        expected = None
        for r in range(args.rounds):
            for spec in (bool(r % 2), not bool(r % 2)):
                before = get_stats()
                choice, t = complete(body, spec, args.tokens)
                after = get_stats()
                if expected is None:
                    expected = choice
                equal = choice == expected
                matches &= equal
                count = t["predicted_n"]
                seconds = t["predicted_ms"] / 1000
                payload = json.dumps(choice, ensure_ascii=False, sort_keys=True).encode()
                trial = dict(case=name, round=r+1, speculative=spec, equal=equal,
                             choice_sha256=hashlib.sha256(payload).hexdigest(),
                             cpu_jobs=after["traffic"]["cpu_jobs"]-before["traffic"]["cpu_jobs"],
                             cached=t["cache_n"], fresh=t["prompt_n"], generated=count,
                             finish=choice["finish_reason"], seconds=seconds,
                             tps=(count-1)/seconds if seconds > 0 else None,
                             passes=after["passes"]-before["passes"],
                             speculation={k: v-before["speculation"].get(k, 0)
                                          for k, v in after["speculation"].items()},
                             paused_s=after["thermal_pause_s"]-before["thermal_pause_s"])
                trials.append(trial)
                print(json.dumps(trial), flush=True)
    for name in args.cases.split(","):
        medians = [statistics.median(t["seconds"] for t in trials
                                     if t["case"] == name and t["speculative"] == spec)
                   for spec in (False, True)]
        print(json.dumps(dict(case=name, target_s=medians[0], speculative_s=medians[1],
                              speedup=medians[0]/medians[1] if medians[1] else None)))
    if not matches:
        raise SystemExit("output mismatch")
    if any(t["fresh"] for t in trials):
        raise SystemExit("missing prefix hit, check cache size")


if __name__ == "__main__":
    main()
