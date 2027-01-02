"""Check the cold BetterBench comparison without a model or network."""
import json
import tempfile
import unittest
from pathlib import Path

from score_betterbench import DEPTHS, SETTINGS, WEIGHTS, score, summarize


def fixture(passes=5, warmup=1):
    config = dict(SETTINGS, warmup=warmup, runs_per_category=passes)
    meta = dict(betterbench_version="26.12.2.2", schema=2, corpus_version="1.0")
    env = dict(model="nemochonk", endpoint="local", notes={})
    tasks = {}
    for key in [*WEIGHTS, "chat", "math"]:
        tasks[key] = [dict(ok=True, category=key, cached_tokens=0, ttft_ms=10, decode_tps=100,
                           completion_tokens=80, prompt_tokens=60, ttfa_ms=10,
                           truncated_in_reasoning=False, finish_reason="stop",
                           reasoning_source="none") for _ in range(passes)]
    writing = dict(**meta, env=dict(env, corpus_hash="e332dceff176d033"),
                   config=dict(config, run_single_stream=True, run_prefill=False),
                   single_stream=tasks)
    reading = dict(**meta, env=env, config=dict(config, run_single_stream=False, run_prefill=True),
                   prefill=[dict(target_depth=k, prompt_tokens=[k] * 8, cached_tokens=[0] * 8,
                                 ttft_ms=[1000] * 8) for k in DEPTHS])
    return writing, reading


class BetterBenchTest(unittest.TestCase):
    def test_weighted_task_medians_and_visible_answer_count(self):
        w, r = fixture()
        w["single_stream"]["code"][0]["decode_tps"] = 1
        for row in w["single_stream"]["code"][1:]:
            row["decode_tps"] = 200
        for row in w["single_stream"]["chat"]:
            row.update(ttft_ms=500, ttfa_ms=None, finish_reason="length",
                       reasoning_source="channel", truncated_in_reasoning=True)
        s = score(w, r)
        self.assertAlmostEqual(s["decode_tps"], 130)
        self.assertAlmostEqual(s["first_token_ms"], 10)
        self.assertEqual((s["timed_answers"], s["ended_in_reasoning"]), (35, 5))

    def test_capped_answer_without_reasoning_evidence_is_unknown(self):
        w, r = fixture()
        row = w["single_stream"]["code"][0]
        row.update(reasoning_source="unknown", finish_reason="length", ttfa_ms=None)
        s = score(w, r)
        self.assertEqual((s["output_limited"], s["unknown_reasoning"]), (1, 1))
        self.assertEqual((s["timed_answers"], s["ended_in_reasoning"]), (39, 0))
        row.update(ttfa_ms=10)
        with self.assertRaises(ValueError):
            score(w, r)

    def test_standard_pass_count(self):
        self.assertEqual(score(*fixture(20, 3))["samples"], 160)
        with self.assertRaises(ValueError):
            score(*fixture(20, 1))

    def test_prefill_adjusted_per_sample(self):
        w, r = fixture()
        r["prefill"][-1]["cached_tokens"] = [0] * 4 + [20000] * 4
        r["prefill"][-1]["ttft_ms"] = [2000] * 4 + [1000] * 4
        s = score(w, r)
        self.assertEqual(s["prefill_tps"][32000], 14000)
        self.assertEqual(s["cached_prompt_tokens"][32000], 80000)
        self.assertEqual(s["best_prefill_tps"], 16000)

    def test_reject_incomplete_or_incomparable_pairs(self):
        for change in (lambda w, r: w["single_stream"]["chat"].pop(),
                       lambda w, r: w["single_stream"]["math"][0].update(cached_tokens=4),
                       lambda w, r: r["prefill"][0]["ttft_ms"].pop(),
                       lambda w, r: r["prefill"][0]["cached_tokens"].__setitem__(1, None),
                       lambda w, r: r["env"].update(model="other"),
                       lambda w, r: w["single_stream"]["code"][2].update(ttfa_ms=0),
                       lambda w, r: w["single_stream"]["math"][1].update(decode_tps=float("nan")),
                       lambda w, r: w["config"].update(temperature=0)):
            w, r = fixture()
            change(w, r)
            with self.assertRaises(ValueError):
                score(w, r)

    def test_keep_both_phases_of_the_middle_decode_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefixes = []
            for name, speed in (("a", 130), ("b", 220), ("c", 40)):
                prefix = str(Path(tmp) / name)
                w, r = fixture()
                for row in w["single_stream"]["code"]:
                    row["decode_tps"] = speed
                for part, data in (("writing", w), ("reading", r)):
                    Path(f"{prefix}-{part}.json").write_text(json.dumps(data), encoding="utf-8")
                prefixes.append(prefix)
            self.assertEqual(summarize(prefixes)["selected"], prefixes[0])
            with self.assertRaises(ValueError):
                summarize(prefixes[:2])
            with self.assertRaises(ValueError):
                summarize([prefixes[0]] * 3)
            with self.assertRaises(ValueError):
                summarize([])
