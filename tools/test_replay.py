"""Accounting at HTTP request boundaries."""
import unittest
from argparse import Namespace
from unittest.mock import patch

from replay import run_series, summarize, sustained, usage


class SeriesTest(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(duration_s=6, rounds=None, run=50, cases=["clients"],
                              pause=0, repeat_input=False, require_cold=True)

    @patch("replay.time.monotonic", side_effect=[100, 102, 106])
    @patch("replay.replay")
    def test_sustained_rate_includes_gaps_and_cooling(self, replay, clock):
        replay.side_effect = [
            dict(requests=[dict(generated=n, cached=0) for n in tokens],
                 elapsed_s=seconds, thermal_pause_s=pause)
            for tokens, seconds, pause in [([50, 50], 1.8, 0), ([30, 50], 3.9, 1.5)]
        ]
        rows = run_series(self.args, None)
        self.assertEqual([call.args[-1] for call in replay.call_args_list], [50, 51])
        self.assertEqual([r["wall_end_s"] for r in rows], [2, 6])
        self.assertEqual(sustained(rows), dict(bursts=2, requests=4, generated=180,
                                               wall_s=6, combined_tps=30, thermal_pause_s=1.5))

    @patch("replay.time.monotonic", side_effect=[0, 7])
    @patch("replay.replay", return_value=dict(requests=[]))
    def test_finishes_the_last_burst(self, replay, clock):
        rows = run_series(self.args, None)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["wall_end_s"], 7)

    @patch("replay.replay", return_value=dict(requests=[dict(cached=1)]))
    def test_duration_rejects_reused_prefix(self, replay):
        with self.assertRaisesRegex(ValueError, "reused a prefix"):
            run_series(self.args, None)

    @patch("replay.time.sleep")
    @patch("replay.replay", return_value=dict(requests=[]))
    def test_fixed_rounds_keep_case_order_and_repeated_marker(self, replay, sleep):
        self.args.duration_s, self.args.rounds = None, 2
        self.args.cases, self.args.pause, self.args.repeat_input = ["4k", "clients"], 1, True
        rows = run_series(self.args, None)
        self.assertEqual([call.args[-2:] for call in replay.call_args_list],
                         [("4k", 50), ("clients", 50)] * 2)
        self.assertEqual(sleep.call_count, 3)
        self.assertTrue(all("wall_end_s" not in r for r in rows))


class UsageTest(unittest.TestCase):
    def test_usage_counts_deltas_and_keeps_current_limits(self):
        old = dict(process_cpu_s=2.5, expert_bytes=200, vram_experts=42)
        new = dict(process_cpu_s=3.25, expert_bytes=800, vram_experts=38, busy_cache=True,
                   cpu_workers=6, long_prefill_cpu_rows=384)
        phase = usage(old, new)
        self.assertEqual(phase["process_cpu_s"], 0.75)
        self.assertEqual(phase["expert_bytes"], 600)
        self.assertEqual(phase["vram_experts"], 38)
        self.assertEqual(phase["cpu_workers"], 6)
        self.assertEqual(phase["long_prefill_cpu_rows"], 384)
        self.assertIs(phase["busy_cache"], True)

    def test_missing_and_reset_counters_do_not_look_like_savings(self):
        new = dict(process_cpu_s=0, expert_bytes=0)
        old = dict(process_cpu_s=5, expert_bytes=900)
        for before in ({}, old):
            for key in new:
                self.assertIsNone(usage(before, new)[key])
                self.assertEqual(usage(new, new)[key], 0)

    def test_summary_requires_all_samples_for_each_usage_median(self):
        def row(i):
            return dict(case="4k", run=i, combined_tps=100, elapsed_s=1,
                        thermal_pause_s=0, last_start_ms=900, requests=[],
                        usage=dict(process_cpu_s=i, expert_bytes=i*10))

        runs = [row(i) for i in [3, 1, 2]]
        self.assertEqual(summarize(runs, ["4k"])["4k"]["process_cpu_s"], 2)
        runs[0]["usage"]["process_cpu_s"] = None
        medians = summarize(runs, ["4k"])["4k"]
        self.assertIsNone(medians["process_cpu_s"])
        self.assertEqual(medians["expert_bytes"], 20)


if __name__ == "__main__":
    unittest.main()
