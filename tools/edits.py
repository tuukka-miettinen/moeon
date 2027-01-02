#!/usr/bin/env python3
"""Measure exact file rewrites through a simulated read and write tool.

The server returns proposed arguments only. No generated code runs, and
the named file is never read or written. Use an otherwise idle server.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request

from replay import idle

SOURCE = """def check_update(path, record):
    if not record.get("name"):
        raise ValueError("name is required")
    version = int(record.get("version", 0))
    if version < 1:
        raise ValueError("version must be positive")
    headers = {"Accept": "application/json", "If-Match": str(version)}
    response = send("PUT", path, headers=headers, data=record)
    if response.status_code == 409:
        raise Conflict(path, version)
    response.raise_for_status()
    return response.json()


def delete(path, version):
    headers = {"Accept": "application/json", "If-Match": str(version)}
    response = send("DELETE", path, headers=headers)
    if response.status_code == 409:
        raise Conflict(path, version)
    response.raise_for_status()
    return None
"""
EXPECTED = SOURCE.replace('"PUT"', '"PATCH"')
CASES = ("raw", "numbered", "nested")
REPLACEMENTS = [
    dict(oldText=line, newText=line.replace('"PUT"', '"PATCH"').replace('"DELETE"', '"POST"'))
    for line in SOURCE.splitlines(True) if "response = send(" in line
]
MODES = ("off", "auto")


def request(case, enabled, tokens):
    numbered = "".join(f"{n:4} | {line}" for n, line in enumerate(SOURCE.splitlines(True), 1))
    result = {"raw": SOURCE, "numbered": numbered, "nested": json.dumps({"content": numbered})}
    instruction = (
        "Replace the PUT method with PATCH in the file. Always use write_file to return "
        "the complete resulting source. Preserve all code and whitespace exactly. "
        "Do not copy any line numbers or add comments."
    )
    read = dict(name="read_file", arguments=json.dumps({"path": "request.py"}))
    messages = [
        dict(role="user", content=instruction),
        dict(role="assistant", content="", tool_calls=[
            dict(id="read_file_01", type="function", function=read)]),
        dict(role="tool", tool_call_id="read_file_01", content=result.get(case, SOURCE)),
    ]
    params = dict(type="object", required=["content"], properties=dict(content=dict(type="string")))
    write = dict(name="write_file", description="Write a complete source file", parameters=params)
    if case == "replacements":
        messages[0]["content"] = (
            "Edit request.py. Change PUT to PATCH and DELETE to POST in the two send calls. "
            "Use the edit tool once. Supply two replacements in file order. For each oldText "
            "and newText give the entire affected line including indentation and final newline."
        )
        item = dict(type="object", required=["oldText", "newText"],
                    properties=dict(oldText=dict(type="string"), newText=dict(type="string")))
        params = dict(type="object", required=["path", "edits"],
                      properties=dict(path=dict(type="string"), edits=dict(type="array", items=item)))
        write = dict(name="edit", description="Replace exact text in a file", parameters=params)
    choice = dict(type="function", function=dict(name=write["name"]))
    return dict(model="nemochonk", temperature=0, seed=1, reasoning_effort="none",
                messages=messages, tools=[dict(type="function", function=write)],
                tool_choice=choice, max_tokens=tokens, moeon_lookup=enabled)


def post(base, body):
    query = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(query, timeout=600) as response:
        return json.load(response)


def check(choice, case="raw"):
    """Compare the supplied argument bytes after JSON decoding."""
    calls = choice["message"].get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("type") != "function":
        return False, None
    tool = calls[0]["function"]
    try:
        args = json.loads(tool["arguments"])
    except (ValueError, KeyError, TypeError):
        return False, None
    digest = hashlib.sha256(json.dumps([tool.get("name"), args, choice["finish_reason"]],
                                      sort_keys=True).encode()).hexdigest()
    name, expected = "write_file", {"content": EXPECTED}
    if case == "replacements":
        name, expected = "edit", {"path": "request.py", "edits": REPLACEMENTS}
    valid = (choice["finish_reason"] == "tool_calls" and tool.get("name") == name
             and args == expected)
    return valid, digest


def measure(args, case, mode, cycle):
    time.sleep(args.pause)
    a = idle(args.base)
    response = post(args.base, request(case, mode == "auto", args.tokens))
    b = idle(args.base)
    if b["requests"] != a["requests"] + 1:
        raise RuntimeError("another request changed the server counters")
    t = response["timings"]
    if not t["cache_n"] or t["prompt_n"]:
        raise RuntimeError("expected an exact prompt hit, check --cache-mib and VRAM")
    correct, digest = check(response["choices"][0], case)
    spec = {k: v - a["speculation"][k] for k, v in b["speculation"].items()}
    output = max(t["predicted_n"] - 1, 0)
    seconds = t["predicted_ms"] / 1000
    return dict(case=case, mode=mode, round=cycle + 1, exact=correct, choice_sha256=digest,
                cached=t["cache_n"], decode_tokens=output, decode_s=seconds,
                decode_tps=output / seconds if seconds > 0 else None,
                passes=b["passes"] - a["passes"],
                copy_proposals=spec["proposed"] - spec["mtp_proposed"],
                copy_accepted=spec["accepted"] - spec["mtp_accepted"],
                mtp_proposals=spec["mtp_proposed"], mtp_accepted=spec["mtp_accepted"],
                cooling_s=b["thermal_pause_s"] - a["thermal_pause_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--tokens", type=int, default=384)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--pause", type=float, default=3)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, "replacements"), default=CASES)
    args = parser.parse_args()
    if args.tokens < 2 or args.rounds < 1 or not math.isfinite(args.pause) or args.pause < 0:
        parser.error("use at least two tokens, one round and a finite nonnegative pause")
    if len(set(args.cases)) != len(args.cases):
        parser.error("use each case only once")
    initial = idle(args.base)
    rows = []
    for index, case in enumerate(args.cases):
        post(args.base, request(case, True, 1))
        for cycle in range(args.rounds):
            for mode in (MODES if (index + cycle) % 2 == 0 else MODES[::-1]):
                r = measure(args, case, mode, cycle)
                print(case, mode, "exact" if r["exact"] else "changed", file=sys.stderr)
                rows.append(r)
    totals = {}
    for mode in MODES:
        items = [r for r in rows if r["mode"] == mode]
        metrics = {k: sum(r[k] for r in items) for k in (
            "exact", "decode_tokens", "decode_s", "passes", "copy_accepted", "copy_proposals",
            "mtp_accepted", "mtp_proposals", "cooling_s")}
        sec = metrics["decode_s"]
        totals[mode] = dict(metrics, requests=len(items),
                            decode_tps=metrics["decode_tokens"] / sec if sec else None)
    print(json.dumps(dict(mtp=initial.get("mtp"), draft_vocab=initial.get("mtp_vocab"),
                          summary=totals, trials=rows), indent=2, allow_nan=False))
    if not all(r["exact"] for r in rows):
        sys.exit("at least one proposed edit differed from the expected file")


if __name__ == "__main__":
    main()
