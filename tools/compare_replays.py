#!/usr/bin/env python3
"""Check two cold, fixed-round replay.py reports before comparing timings."""
import argparse
import json
import re
from pathlib import Path

import replay_gpu
from replay import CASES, summarize, sustained

DIGESTS = ("request_sha256", "sha256", "answer_sha256")


def requests(report):
    """Keep the request order across batches and pair each burst by client."""
    opts = report["options"]
    if not opts["require_cold"] or opts["repeat_input"] or opts["duration_s"] is not None:
        raise ValueError("use fixed rounds with --require-cold on two fresh servers")
    cases, rounds = opts["cases"], opts["rounds"]
    if not cases or not set(cases) <= set(CASES) or rounds < 1:
        raise ValueError("expected at least one case and one round")
    rows = report["measurements"]
    if len(rows) != rounds * len(cases):
        raise ValueError("incomplete replay")
    for i, batch in enumerate(rows):
        case = cases[i % len(cases)]
        run = opts["run"] + i // len(cases)
        size = opts["clients"] if case == "clients" else 1
        if (batch["case"], batch["run"], batch["clients"]) != (case, run, size):
            raise ValueError(f"unexpected batch for {case} run {run}")
        items = sorted(batch["requests"], key=lambda r: r["client"])
        if size < 1 or [r["client"] for r in items] != list(range(size)):
            raise ValueError(f"missing or duplicate client for {case} run {run}")
        for r in items:
            label = f"{case} run {run} client {r['client']}"
            if r["cached"] or not r["finish"]:
                raise ValueError(f"{label} reused a prefix or did not finish")
            for key in DIGESTS:
                if not re.fullmatch("[0-9a-f]{64}", r.get(key, "")):
                    raise ValueError(f"{label} needs {key} from the current replay.py")
            yield label, r


def check(before, after):
    if before["options"] != after["options"]:
        raise ValueError("different replay options")
    for key in ("engine", "model", "precision_profile", "max_ctx", "slots",
                "configured_experts", "vram_experts"):
        if before["engine"][key] != after["engine"][key]:
            raise ValueError(f"different initial server setting {key}")
    count = 0
    for (label, a), (_, b) in zip(requests(before), requests(after), strict=True):
        for key in (*DIGESTS, "fresh", "generated", "finish"):
            if a[key] != b[key]:
                raise ValueError(f"{label} differs in {key}")
        count += 1
    return count


def totals(rows):
    """Recompute wall rate and energy from the matched bursts."""
    result = {}
    if "wall_end_s" in rows[-1]:
        wall = sustained(rows)
        for key in ("combined_tps", "wall_s", "thermal_pause_s"):
            result[key] = wall[key]
        for key, seconds in wall.get("thermal_pause_by_trigger_s", {}).items():
            result[f"pause_{key}_s"] = seconds
    if all("gpu" in r for r in rows):
        gpu = replay_gpu.total(rows)
        result.update(gpu_watts=gpu["mean"]["watts"], gpu_j_per_token=gpu["joules_per_token"])
        for key, peak in gpu["peak"].items():
            result["gpu_" + key] = gpu["mean"][key]
            result["peak_" + key] = peak
        if "busy_pct" in gpu["mean"]:
            result["gpu_busy_pct"] = gpu["mean"]["busy_pct"]
        if "busy_95" in gpu:
            load = gpu["busy_95"]
            result["busy95_s"] = load["seconds"]
            for key, value in load["mean"].items():
                if key != "busy_pct":
                    result["busy95_" + key] = value
    return result


def compare_row(case, key, x, y):
    if x is None or y is None:
        return
    if key.endswith("_c"):
        delta = f"{y - x:+.1f} °C"
    else:
        delta = f"{y / x - 1:+.1%}" if x else "–"
    print(f"{case:<10} {key:<18} {x:12.3f} {y:12.3f} {delta:>9}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    try:
        reports = [json.loads(path.read_text()) for path in (args.baseline, args.candidate)]
        count = check(*reports)
        cases = reports[0]["options"]["cases"]
        a, b = [summarize(r["measurements"], cases) for r in reports]
        first, second = [totals(r["measurements"]) for r in reports]
    except (OSError, KeyError, ValueError, TypeError) as err:
        p.error(str(err))
    print(f"Matched {count} requests and reply digests. Check logits separately with precision quick.")
    print(f"{'case':<10} {'median':<18} {'baseline':>12} {'candidate':>12} {'change':>9}")
    for case in a:
        for key in ("first_ms", "visible_ms", "prefill_tps", "active_prefill_tps", "decode_tps",
                    "active_decode_tps", "tokens_per_pass", "decode_pass_ms", "combined_tps",
                    "p99_gap_ms", "max_gap_ms", "thermal_pause_s",
                    "gpu_watts", "gpu_j_per_token", "gpu_edge_c", "gpu_junction_c", "gpu_mem_c"):
            compare_row(case, key, a[case].get(key), b[case].get(key))
    if first and second:
        print(f"{'case':<10} {'whole replay':<18} {'baseline':>12} {'candidate':>12} {'change':>9}")
        for key, value in first.items():
            compare_row("all", key, value, second.get(key))


if __name__ == "__main__":
    main()
