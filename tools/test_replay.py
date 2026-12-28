"""Accounting at HTTP request boundaries."""
import unittest

from replay import summarize, usage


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
