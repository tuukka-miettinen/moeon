"""Offline checks for the profile report. Run python3 -B tools/test_timings.py."""
import json
import unittest

from timings import summarize


def records(width=3, verify=True):
    cpu = dict(verify=verify, elapsed_us=1250, paused_us=200,
               host_us=dict(plan=34.5, route_wait=370),
               routed=width * 280, resident=width * 210, cpu_jobs=1,
               promotions=1, pairs_copied=2, expert_bytes=6684672)
    return [f"host target {width} {json.dumps(cpu)}",
            f'trace target {width} {{"wait_experts": 100.0}}']


class TimingsTest(unittest.TestCase):
    def test_select_rows(self):
        lines = ["started", *records(4096, False), 'trace draft 1 {"head":100}',
                 *records(), *records(), *records(1, False)]
        got = summarize(lines, 1, 3)
        self.assertEqual(got["target_passes"], 3)
        self.assertEqual(got["verification_passes"], 2)
        self.assertEqual(got["target_rows"], 7)
        self.assertEqual(got["size_histogram"], {1: 1, 3: 2})
        self.assertEqual(got["elapsed_target_ms"], 3.75)
        self.assertEqual(got["cooling_target_ms"], 0.6)
        self.assertEqual(got["traffic"]["routed"], 1960)
        self.assertEqual(got["traffic"]["expert_bytes"], 20054016)
        self.assertEqual(got["host_intervals_ms"]["plan"], 0.1035)
        self.assertEqual(got["gpu_intervals_ms"]["wait_experts"], 0.3)
        self.assertEqual(got["full_log"]["target_passes"], 4)
        self.assertEqual(got["full_log"]["draft_intervals_ms"]["head"], 0.1)

    def test_partial_expert_copies_and_old_traces(self):
        old = records()
        new = [old[0].replace('"pairs_copied": 2', '"pairs_copied": 1, "up_only_copied": 1, "down_only_copied": 1'), old[1]]
        counts = summarize(old + new, 1, 4)["traffic"]
        self.assertEqual(counts["up_only_copied"], 1)
        self.assertEqual(counts["down_only_copied"], 1)
        self.assertEqual(counts["pairs_copied"], 3)
        self.assertEqual(counts["expert_bytes"], 13369344)
        self.assertEqual(counts["compact_copies"], 0)

    def test_compact_transfers_already_exclude_padding(self):
        old = records()
        new = [old[0].replace('"expert_bytes": 6684672',
                              '"compact_copies": 2, "expert_bytes": 6553600'), old[1]]
        counts = summarize(old + new, 1, 4)["traffic"]
        self.assertEqual(counts["compact_copies"], 2)
        self.assertEqual(counts["expert_bytes"], 6684672 + 6553600)

    def test_bad_trace(self):
        for lines in ([], records()[:1], records()[1:], records()[:1] * 2,
                      [records()[0], records(2)[1]], ["trace target 1 null"],
                      ['trace draft 1 {"head": -1}'], ['trace draft 1 {"head": NaN}'],
                      records(2, 1), records(0)):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                summarize(lines, 1, 16384)

    def test_no_matching_pass(self):
        with self.assertRaisesRegex(ValueError, "no complete"):
            summarize(records(32), 1, 16)


if __name__ == "__main__":
    unittest.main()
