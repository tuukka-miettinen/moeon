#!/usr/bin/env python3
"""Compare cold first-token latency, generation and packed throughput.

Use an idle server. Prompts are synthetic. This tool never executes model
output and never stores completions. A run identifier and response digests
make repeated configurations easy to compare.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import secrets
import statistics
import sys
import threading
import time
import urllib.request

if __package__:
    from . import replay_gpu
else:
    import replay_gpu

DEFAULT_CASES = ("short", "code", "4k", "16k", "clients")
# Both the long input and the sustained code generation case are opt-in.
CASES = DEFAULT_CASES + ("1m", "queue")
EXPECTED = {"short": 44, "code": 1058, "4k": 4096, "16k": 16360, "1m": 1048576 - 128,
            "queue": 262}

QUEUE = (
    "Implement a production-quality, self-contained Python 3.12 standard-library task queue with "
    "a SQLite backing store, including the code, tests, and CLI. We need a working small project "
    "from scratch."
    "\n1. Show all the files as complete source code, no ellipses or omissions. Use type hints and "
    "docstrings. Include a schema migration, data classes, transactions, renewable leases, "
    "priority with FIFO ties, idempotent enqueue and acknowledgement, retries with exponential "
    "backoff and jitter, and a dead letter queue. Make the clock injectable for deterministic "
    "testing."
    "\n2. Implement concurrent workers, a graceful shutdown path with signal handling, structured "
    "logging and a statistics endpoint using the standard library. Explain failure recovery, "
    "lease loss and duplicate processing with concrete examples."
    "\n3. Include a complete argparse interface and executable examples for every subcommand. Each "
    "path must handle errors."
    "\n4. Write a full unittest suite with at least thirty distinct test cases. Include "
    "transactions failing midway, worker races with multiple database connections, expired "
    "leases, a process restart, and a fake clock. Test CLI and statistics output too."
    "\n5. Conclude with a README and a worked example of two workers processing a backlog with "
    "failures. Give complete code and explanations in one response."
)

TASKS = (
    "Implement an iterator over neighboring items in Python. Include type hints and tests.",
    "Write a Rust function for merging sorted lists and add two unit tests.",
    "Review the trade-offs of appending to a file from several threads. Give a safe implementation.",
    "Implement an LRU cache using the Python standard library. Explain the complexity.",
    "How would you debug a flaky test that sometimes reads a partial JSON file? Give examples.",
    "Write a shell function that processes file names containing spaces and newlines. Explain it.",
    "Implement a UTF-8 byte limit in Rust that preserves character boundaries. Include tests.",
    "Write a table-driven test for a Python function that normalizes relative paths. Explain each case.",
)


def prompt(case, run, index=0):
    """Fixed-width run and client IDs avoid accidentally replaying a cached tail."""
    if case == "queue":
        return f"Run {run:08d}.\n" + QUEUE
    # All log prompts start with the same 311 records. Use distinct
    # markers so a longer request cannot restore a shorter checkpoint.
    tag = {"16k": 16, "1m": 99}.get(case, index)
    marker = f"Run {run:08d} client {tag:02d}\n"
    if case == "clients":
        return marker + TASKS[index]
    if case == "short":
        return marker + "How does an LRU cache handle a miss? Walk through a small example and write the code."
    if case == "code":
        rows = "\n".join(f"const SLOT_{i:03d}: usize = {i:03d};" for i in range(103))
        return marker + rows + "\nSuggest a Rust refactor and write its tests. Include an executable example."
    rows = {"4k": 311, "16k": 1254, "1m": 80645}[case]
    data = "\n".join(f"job {i:06d} queue {i % 5} state ready runtime {i % 100:02d}" for i in range(rows))
    suffix = {"4k": "", "16k": " Include an executable example.",
              "1m": " Include an executable example. Explain your design choices."}
    return marker + data + "\nWrite Python code that groups these jobs by queue, computes mean runtime and looks up a job by ID. Include one test. Use type hints." + suffix[case]


def get(base, path):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=10) as response:
        return json.load(response)


def idle(base):
    for _ in range(60):
        stats = get(base, "/stats")
        if not (stats.get("active") or stats.get("queued")):
            return stats
        time.sleep(0.05)
    raise RuntimeError("another request is active on the benchmark server")


def per_second(count, ms):
    return count * 1000 / ms if count > 0 and ms > 0 else None


def cooling_rates(timing):
    """Keep wall rates comparable with servers that predate per-phase counters."""
    if "prompt_pause_ms" not in timing and "predicted_pause_ms" not in timing:
        return {}
    result = {}
    for phase, label, skip in (("prompt", "prefill", 0), ("predicted", "decode", 1)):
        elapsed = timing[f"{phase}_ms"]
        pause = timing.get(f"{phase}_pause_ms")
        if pause is None or not 0 <= pause <= elapsed:
            raise RuntimeError(f"invalid cooling time for {phase}")
        result[f"{label}_pause_ms"] = pause
        result[f"active_{label}_tps"] = per_second(timing[f"{phase}_n"] - skip, elapsed - pause)
    return result


def draft_metrics(timing):
    """Separate draft acceptance from the time spent on each target pass."""
    if "decode_passes" not in timing or "speculation" not in timing:
        return {}
    passes = timing["decode_passes"]
    spec = timing["speculation"]
    generated = timing["predicted_n"] - 1
    if generated != passes + spec["accepted"] or not 0 <= passes <= generated:
        raise RuntimeError("inconsistent decode and acceptance counts")
    return dict(decode_passes=passes, speculation=spec,
                tokens_per_pass=generated / passes if passes else None,
                decode_pass_ms=timing["predicted_ms"] / passes if passes else None)


def measure(args, case, run, index, gate):
    body = dict(
        model="nemochonk", temperature=0, seed=index + 1,
        messages=[{"role": "user", "content": prompt(case, run, index)}],
        reasoning_effort="none" if case in ("clients", "code", "queue") else "low",
        max_tokens=1 if case == "code" else args.tokens,
        stream=True, stream_options={"include_usage": True},
    )
    if args.mtp_depth is not None:
        body["moeon_mtp_depth"] = args.mtp_depth
    if args.no_lookup:
        body["moeon_lookup"] = False
    req = urllib.request.Request(
        args.base.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"})
    digest = hashlib.sha256()
    # Keep the original combined digest for old reports. Moving text into
    # reasoning can leave that digest unchanged but alter the visible reply.
    answer = hashlib.sha256()
    visible = first = finish = timing = None
    previous = None
    gaps = []
    done = False
    gate.wait(timeout=20)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=14400 if case == "1m" else 600) as response:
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
                now = time.monotonic()
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                if delta.get("reasoning_content") or delta.get("content"):
                    if previous is not None:
                        gaps.append((now-previous)*1000)
                    previous = now
                for field in ("reasoning_content", "content"):
                    text = delta.get(field)
                    if text:
                        first = first or now
                        digest.update(text.encode("utf-8"))
                        if field == "content":
                            answer.update(text.encode("utf-8"))
                            visible = visible or now
    end = time.monotonic()
    if not (done and finish and timing):
        raise RuntimeError(f"incomplete stream for {case} / client {index}")
    fresh = timing["prompt_n"]
    cached = timing["cache_n"]
    if case in EXPECTED and fresh + cached != EXPECTED[case]:
        raise RuntimeError(f"prompt length changed for {case}: {fresh + cached}")
    count = timing["predicted_n"]
    gaps.sort()
    return dict(
        client=index, start=start, end=end,
        first_ms=(first-start)*1000 if first else None,
        visible_ms=(visible-start)*1000 if visible else None,
        p99_gap_ms=gaps[math.ceil(0.99*len(gaps))-1] if gaps else None,
        max_gap_ms=gaps[-1] if gaps else None,
        total_ms=(end-start)*1000, finish=finish, generated=count,
        fresh=fresh, cached=cached,
        prefill_tps=per_second(fresh, timing["prompt_ms"]),
        decode_tps=per_second(count-1, timing["predicted_ms"]),
        queue_ms=timing.get("queue_ms"), sha256=digest.hexdigest(),
        request_sha256=hashlib.sha256(req.data).hexdigest(), answer_sha256=answer.hexdigest(),
        **cooling_rates(timing), **draft_metrics(timing),
    )


def usage(before, after):
    """Report one idle-to-idle interval. Older servers lack some counters."""
    result = {}
    pauses = "thermal_pause_by_trigger_s"
    if pauses in before and pauses in after:
        result[pauses] = {k: v - before[pauses][k] for k, v in after[pauses].items()
                          if k in before[pauses] and v >= before[pauses][k]}
    for key in ("process_cpu_s", "expert_bytes", "kv_spill_written_bytes", "kv_staged_bytes",
                "host_prefix_hits", "host_prefix_stores"):
        a, b = before.get(key), after.get(key)
        result[key] = b - a if a is not None and b is not None and b >= a else None
    for key in ("cpu_workers", "bulk_cpu_workers", "prefill_cpu_rows", "long_prefill_cpu_rows",
                "mtp", "mtp_vocab", "mtp_adaptive",
                "busy_cache", "vram_experts", "workspace_experts", "cpu_pacing", "gpu_pacing",
                "prefix_cache_bytes", "host_prefix_bytes",
                "kv_spill_gib", "kv_window", "kv_spill_bytes", "kv_index_bytes"):
        result[key] = after.get(key)
    return result


def replay(args, pool, case, run):
    clients = args.clients if case == "clients" else 1
    gate = threading.Barrier(clients)
    before = idle(args.base)
    with replay_gpu.sample(args.gpu_card) as readings:
        rows = list(pool.map(lambda i: measure(args, case, run, i, gate), range(clients)))
    after = idle(args.base)
    start = min(r["start"] for r in rows)
    seconds = max(r["end"] for r in rows) - start
    last = None
    if all(r["first_ms"] is not None for r in rows):
        last = max(1000*(r["start"]-start)+r["first_ms"] for r in rows)
    count = sum(r["generated"] for r in rows)
    for row in rows:
        del row["start"], row["end"]
    delta = {k: v - before.get("traffic", {}).get(k, 0)
             for k, v in after.get("traffic", {}).items()}
    report = dict(case=case, run=run, clients=clients, requests=rows,
                  combined_tps=count/seconds, last_start_ms=last, elapsed_s=seconds,
                  thermal_pause_s=after.get("thermal_pause_s", 0) - before.get("thermal_pause_s", 0),
                  traffic=delta, usage=usage(before, after), peak_fan_rpm=after.get("peak_fan_rpm"),
                  sensors=after.get("sensors"), cpu=after.get("cpu_sensor"))
    if readings:
        report["gpu"] = replay_gpu.summarize(readings, start, start + seconds, count)
    started = f"{last:.1f} ms" if last is not None else "unavailable"
    cached = sum(r["cached"] for r in rows)
    print(f"{run} {case} first {started}, {count} tokens, {cached} cached, "
          f"{count/seconds:.2f} tok/s including input", file=sys.stderr, flush=True)
    return report


def summarize(rows, cases):
    result = {}
    for case in cases:
        runs = [r for r in rows if r["case"] == case]
        group = {k: statistics.median(r[k] for r in runs)
                 for k in ("combined_tps", "elapsed_s", "thermal_pause_s")}
        for key in ("process_cpu_s", "expert_bytes"):
            values = [r["usage"][key] for r in runs]
            group[key] = statistics.median(values) if None not in values else None
        if all("gpu" in r for r in runs):
            for key in ("watts", "edge_c", "junction_c", "mem_c"):
                group["gpu_" + key] = statistics.median(r["gpu"]["mean"][key] for r in runs)
            values = [r["gpu"]["joules_per_token"] for r in runs]
            group["gpu_j_per_token"] = statistics.median(values) if None not in values else None
        starts = [r["last_start_ms"] for r in runs if r["last_start_ms"] is not None]
        group["last_start_ms"] = statistics.median(starts) if starts else None
        requests = [r for batch in runs for r in batch["requests"]]
        fields = ["first_ms", "visible_ms", "prefill_tps", "decode_tps"]
        if requests and all("prefill_pause_ms" in r for r in requests):
            fields += ["prefill_pause_ms", "decode_pause_ms", "active_prefill_tps", "active_decode_tps"]
        if requests and all("tokens_per_pass" in r for r in requests):
            fields += ["tokens_per_pass", "decode_pass_ms"]
        if requests and all("p99_gap_ms" in r for r in requests):
            fields += ["p99_gap_ms", "max_gap_ms"]
        for k in fields:
            values = [r[k] for r in requests if r[k] is not None]
            group[k] = statistics.median(values) if values else None
        group["cache_hits"] = sum(r["cached"] > 0 for r in requests)
        if len(runs) > 1 and len({r["run"] for r in runs}) == 1:
            def key(row):
                return row["sha256"], row["finish"], row["generated"]

            baseline = {r["client"]: key(r) for r in runs[0]["requests"]}
            later = [r for batch in runs[1:] for r in batch["requests"]]
            group["agreement"] = {
                "matched": sum(key(r) == baseline[r["client"]] for r in later),
                "compared": len(later),
            }
        result[case] = group
    return result


def run_series(args, pool):
    """Time complete bursts, including synchronization and stats between them."""
    rows = []
    start = time.monotonic()
    i = 0
    while args.rounds is None or i < args.rounds:
        run = args.run if args.repeat_input else args.run + i
        if run > 99_999_999:
            raise ValueError("run ID exceeded eight digits. Pick a smaller starting ID.")
        for case in args.cases:
            if rows and args.pause:
                time.sleep(args.pause)
            result = replay(args, pool, case, run)
            if args.require_cold and any(r["cached"] for r in result["requests"]):
                raise ValueError(f"{case} reused a prefix. Pick a new run ID or start a fresh server.")
            rows.append(result)
        i += 1
        if args.duration_s is not None or args.cases == ["queue"]:
            elapsed = time.monotonic() - start
            rows[-1]["wall_end_s"] = elapsed
            if args.duration_s is not None and elapsed >= args.duration_s:
                break
    return rows


def sustained(rows):
    seconds = rows[-1]["wall_end_s"]
    requests = [r for batch in rows for r in batch["requests"]]
    tokens = sum(r["generated"] for r in requests)
    result = dict(bursts=len(rows), requests=len(requests), generated=tokens,
                  wall_s=seconds, combined_tps=tokens/seconds,
                  thermal_pause_s=sum(r["thermal_pause_s"] for r in rows))
    key = "thermal_pause_by_trigger_s"
    parts = [r.get("usage", {}).get(key, {}) for r in rows]
    if parts[0] and all(p.keys() == parts[0].keys() for p in parts):
        result[key] = {k: sum(p[k] for p in parts) for k in parts[0]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--gpu-card", type=int, metavar="N",
                        help="sample power and temperatures of local /sys/class/drm/cardN")
    parser.add_argument("--cases", choices=CASES, nargs="+",
                        help="optional cases include 1m (needs --context 1048576) and "
                             "queue (single-client coding, try --tokens 8192)")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--rounds", type=int)
    length.add_argument("--duration-s", type=int,
                        help="repeat clients or queue for this many seconds, finishing the last burst")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--require-cold", action="store_true",
                      help="fail if any request restores a cached prefix")
    mode.add_argument("--repeat-input", action="store_true",
                        help="reuse the first round's prompts and check response digests by client")
    parser.add_argument("--clients", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--run", type=int, default=secrets.randbelow(90_000_000))
    parser.add_argument("--mtp-depth", type=int, choices=range(5))
    parser.add_argument("--no-lookup", action="store_true")
    parser.add_argument("--pause", type=float)
    args = parser.parse_args()
    if args.gpu_card is not None and args.gpu_card < 0:
        parser.error("--gpu-card needs a nonnegative card number")
    if args.duration_s is not None:
        if args.duration_s <= 0 or args.cases not in (None, ["clients"], ["queue"]) or args.pause:
            parser.error("--duration-s needs positive seconds, either clients or queue and zero pause")
        args.cases, args.pause = args.cases or ["clients"], 0
    else:
        args.cases = args.cases or DEFAULT_CASES
        args.rounds = 1 if args.rounds is None else args.rounds
        args.pause = 1 if args.pause is None else args.pause
        if not 1 <= args.rounds <= 100:
            parser.error("rounds must be between 1 and 100")
    if not (0 <= args.run <= 99_999_900 and
            1 <= args.tokens <= 8192 and math.isfinite(args.pause) and args.pause >= 0):
        parser.error("check run, token limit and pause duration")
    health = get(args.base, "/health")
    if health.get("engine") != "moeon":
        parser.error("expected a moeon endpoint")
    if "1m" in args.cases and health.get("max_ctx", 0) < 1048576:
        parser.error("1m needs a server started with --context 1048576")
    if "1m" in args.cases and EXPECTED["1m"] + args.tokens > health["max_ctx"]:
        parser.error("the 1m prompt leaves space for at most 128 output tokens")
    opts = vars(args).copy()
    opts.pop("base")
    if args.gpu_card is None:
        opts.pop("gpu_card")
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        try:
            rows = run_series(args, pool)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    report = dict(engine=health, options=opts, medians=summarize(rows, args.cases),
                  measurements=rows)
    if args.gpu_card is not None:
        report["gpu"] = replay_gpu.total(rows)
    if "wall_end_s" in rows[-1]:
        report["sustained"] = sustained(rows)
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
