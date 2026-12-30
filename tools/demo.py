#!/usr/bin/env python3
"""Run a synthetic tool call during a long prefill, then edit the log question.

Use an idle server with at least two slots. All tool results are fixtures.
No code runs and no files are read on behalf of the model.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import time

from agents import complete, run
from context import edited_question
from interleave import check_history, log_prompt
from replay import get, idle


def wait_for_prefill(base, job, length):
    deadline = time.monotonic() + 30
    while not job.done() and time.monotonic() < deadline:
        sessions = get(base, "/stats").get("sessions", [])
        if not job.done() and any(s["prompt"] == length and not s["generated"] for s in sessions):
            return
        time.sleep(0.01)
    if job.done():
        job.result()  # Surface a server error before reporting a missed overlap.
    raise RuntimeError("no concurrent prefill observed, try a fresh marker")


def demo(base, marker, length):
    messages, code = log_prompt(marker, length)
    before = idle(base)
    with ThreadPoolExecutor(1) as pool:
        log = pool.submit(complete, base, messages=messages, priority=0,
                          reasoning_effort="none", max_tokens=32)
        wait_for_prefill(base, log, length)
        agent = run(base, 0, marker, 32)
        answered_first = not log.done()
        answer, initial = log.result()
    if not agent["correct"]:
        raise RuntimeError("the tool result did not produce the expected verification string")
    if initial["cache_n"] or initial["prompt_n"] != length:
        raise RuntimeError("expected a fresh log of the requested size, try a new marker")
    if initial["finish"] != "stop" or answer["content"].strip() != code:
        raise RuntimeError("wrong approval code in the original log")

    answer, edit = complete(base, messages=edited_question(messages),
                            reasoning_effort="none", max_tokens=32)
    check_history(length, edit["cache_n"])
    if edit["finish"] != "stop" or answer["content"].strip() != "PASS-" + code:
        raise RuntimeError("wrong answer after editing the question")
    after = idle(base)
    return dict(marker=marker, log_tokens=length, log_answer=code,
                log_first_text_ms=round(initial["first_visible_ms"]),
                read_file_ms=round(agent["call"]["first_visible_ms"]),
                tool_answer_verified=agent["correct"],
                tool_answer_first_text_ms=round(agent["resume"]["first_visible_ms"]),
                tool_answer_before_log=answered_first,
                edit_answer=answer["content"].strip(), edit_reused=edit["cache_n"],
                edit_new=edit["prompt_n"], edit_first_text_ms=round(edit["first_visible_ms"]),
                cooling_ms=round(1000 * (after["thermal_pause_s"] - before["thermal_pause_s"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--marker", type=int, default=secrets.randbelow(900000))
    parser.add_argument("--length", type=int, default=16360)
    args = parser.parse_args()
    health = get(args.base, "/health")
    if health.get("engine") != "moeon" or health["slots"] < 2:
        parser.error("use a moeon endpoint with at least two slots")
    if not 0 <= args.marker <= 999999 or not 4096 <= args.length <= min(64512, health["max_ctx"] - 128):
        parser.error("check marker, length and server context")
    print(json.dumps(demo(args.base, args.marker, args.length), indent=2))


if __name__ == "__main__":
    main()
