#!/usr/bin/env python3
"""Score paired BetterBench writing and reading runs like Pyroclast v0.7.6."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

WEIGHTS = {"code": 0.30, "reasoning": 0.20, "prose": 0.15, "json": 0.15,
           "file_edit": 0.10, "summarization": 0.10}
DEPTHS = [2000, 8000, 16000, 32000]
SAMPLE_SIZES = {5: 1, 20: 3}  # timed passes per task and warmups
SETTINGS = dict(temperature=0.7, top_p=0.95, top_k=20, greedy=False, seed=None,
                unique_nonce=True, run_concurrency=False, prefill_depths=DEPTHS,
                prefill_runs=8, prefill_warmup=2, prefill_max_tokens=16, weights=WEIGHTS)


def identity(data):
    env = data["env"]
    return env["model"], env["endpoint"], env["notes"], data["config"]["runs_per_category"]


def check(data, writing):
    if (data["betterbench_version"] != "26.12.2.2" or data["schema"] != 2
            or data["corpus_version"] != "1.0"):
        raise ValueError("use BetterBench 26.12.2.2")
    count = data["config"]["runs_per_category"]
    if count not in SAMPLE_SIZES:
        raise ValueError("use the default or quick pass count")
    expected = dict(SETTINGS, warmup=SAMPLE_SIZES[count], run_single_stream=writing,
                    run_prefill=not writing)
    for k, value in expected.items():
        if data["config"][k] != value:
            raise ValueError(f"unexpected {k} in the BetterBench config")


def score(writing, reading):
    check(writing, True)
    check(reading, False)
    if identity(writing) != identity(reading):
        raise ValueError("the two phases used different models, endpoints, notes or sample sizes")
    tasks = writing["single_stream"]
    if (writing["env"]["corpus_hash"] != "e332dceff176d033"
            or set(tasks) != WEIGHTS.keys() | {"math", "chat"}):
        raise ValueError("expected the eight standard tasks")
    answers = []
    truncated = ended_in_reasoning = unknown = 0
    for task, runs in tasks.items():
        if len(runs) != writing["config"]["runs_per_category"]:
            raise ValueError(f"incomplete samples for {task}")
        for row in runs:
            if not row["ok"] or row["category"] != task or row["cached_tokens"] != 0:
                raise ValueError(f"failed, cached or missing usage for {task}")
            if (not all(x and x > 0 and math.isfinite(x) for x in (row["ttft_ms"], row["decode_tps"]))
                    or not all(type(x) is int and x > 0 for x in (row["completion_tokens"], row["prompt_tokens"]))):
                raise ValueError(f"invalid timing or token count for {task}")
            capped = row["finish_reason"] == "length"
            uncertain = row["reasoning_source"] == "unknown"
            answer = row["ttfa_ms"]
            if answer is not None:
                if (not math.isfinite(answer) or answer < row["ttft_ms"]
                        or row["truncated_in_reasoning"] or uncertain):
                    raise ValueError(f"invalid answer timing for {task}")
                answers.append(answer)
            truncated += capped
            ended_in_reasoning += int(row["truncated_in_reasoning"])
            unknown += uncertain

    def weighted(metric):
        return sum(weight * median(row[metric] for row in tasks[k])
                   for k, weight in WEIGHTS.items()) / sum(WEIGHTS.values())

    # Subtract reused tokens before taking each median. A missing cache
    # count would silently inflate prefill on a server with prefix caching.
    speeds, lengths, cached = {}, {}, {}
    if [d["target_depth"] for d in reading["prefill"]] != DEPTHS:
        raise ValueError("expected all four target depths")
    for d in reading["prefill"]:
        depth = d["target_depth"]
        samples = []
        for n, reused, ms in zip(d["prompt_tokens"], d["cached_tokens"], d["ttft_ms"], strict=True):
            if (not isinstance(n, int) or not isinstance(reused, int) or not 0 <= reused < n
                    or not ms or ms <= 0 or not math.isfinite(ms)):
                raise ValueError(f"invalid token counts or latency at {depth}")
            samples.append(1000 * (n - reused) / ms)
        if len(samples) != 8:
            raise ValueError(f"expected eight prefill samples at {depth}")
        speeds[depth] = median(samples)
        lengths[depth] = median(d["prompt_tokens"])
        cached[depth] = sum(d["cached_tokens"])
    return dict(samples=sum(map(len, tasks.values())), first_token_ms=weighted("ttft_ms"),
                decode_tps=weighted("decode_tps"),
                median_answer_ms=median(answers) if answers else None, timed_answers=len(answers),
                output_limited=truncated, ended_in_reasoning=ended_in_reasoning,
                unknown_reasoning=unknown, prefill_tps=speeds,
                median_prompt_tokens=lengths, cached_prompt_tokens=cached,
                best_prefill_tps=max(speeds.values()))


def summarize(prefixes):
    if len(set(map(Path, prefixes))) != len(prefixes):
        raise ValueError("use a different prefix for each run")
    if len(prefixes) % 2 != 1:
        raise ValueError("provide an odd number of paired runs")
    runs = []
    first = None
    for prefix in prefixes:
        writing, reading = [json.loads(Path(f"{prefix}-{part}.json").read_text(encoding="utf-8"))
                            for part in ("writing", "reading")]
        result = score(writing, reading)
        current = identity(writing)
        if first and first != current:
            raise ValueError("use the same model, endpoint, settings and sample size throughout")
        first = current
        runs.append(dict(prefix=str(prefix), **result))
    ordered = sorted(runs, key=lambda row: row["decode_tps"])
    return dict(selected=ordered[len(ordered) // 2]["prefix"], runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", nargs="+", help="prefix of PREFIX-writing.json and PREFIX-reading.json")
    try:
        print(json.dumps(summarize(parser.parse_args().prefixes), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
