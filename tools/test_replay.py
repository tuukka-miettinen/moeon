"""Accounting at HTTP request boundaries."""
import hashlib
import io
import json
import threading
import unittest
from argparse import Namespace
from unittest.mock import patch

from replay import (CASES, DEFAULT_CASES, EXPECTED, cooling_rates, draft_metrics,
                    measure, prompt, run_series, summarize, sustained, usage)


class DigestTest(unittest.TestCase):
    def test_sustained_coding_prompt_is_stable_and_opt_in(self):
        self.assertIn("queue", CASES)
        self.assertNotIn("queue", DEFAULT_CASES)
        self.assertEqual(EXPECTED["queue"], 262)
        body = prompt("queue", 68074500)
        self.assertEqual(hashlib.sha256(body.encode()).hexdigest(),
                         "ba10d5400ba8c5cf923deb67687ad1408a0df3ad7cf326af71bcd720e742a106")
        self.assertNotEqual(body, prompt("queue", 68074501))

    @patch("replay.time.monotonic", side_effect=[10, 11, 12, 12.25, 12.375, 12.75, 13])
    @patch("replay.urllib.request.urlopen")
    def test_gaps_measure_only_successive_content_events(self, urlopen, clock):
        args = Namespace(base="http://example.invalid", tokens=8192, mtp_depth=None, no_lookup=False)
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "plan", "content": "a"}}]},
            {"choices": [{"delta": {"content": "b"}}]},
            {"choices": [{"delta": {"content": "c"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "timings": dict(prompt_n=262, cache_n=0, predicted_n=4, prompt_ms=20, predicted_ms=15)},
        ]
        lines = [b"data: " + json.dumps(event).encode() for event in events]
        urlopen.return_value = io.BytesIO(b"\n".join(lines + [b"data: [DONE]"]))
        row = measure(args, "queue", 7, 0, threading.Barrier(1))
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual((body["reasoning_effort"], body["max_tokens"]), ("none", 8192))
        self.assertEqual(row["first_ms"], 2000)
        self.assertEqual((row["p99_gap_ms"], row["max_gap_ms"]), (250, 250))

    def test_long_context_is_opt_in_and_cannot_reuse_a_shorter_marker(self):
        self.assertIn("1m", CASES)
        self.assertNotIn("1m", DEFAULT_CASES)
        self.assertEqual(EXPECTED["1m"] + 128, 1 << 20)
        long = prompt("1m", 7)
        self.assertEqual(long.count("\njob "), 80645)
        for case in ("4k", "16k"):
            self.assertNotEqual(long.partition("\n")[0], prompt(case, 7).partition("\n")[0])

    @patch("replay.urllib.request.urlopen")
    def test_hashes_actual_body_and_visible_answer_across_chunks(self, urlopen):
        args = Namespace(base="http://example.invalid", tokens=3, mtp_depth=None, no_lookup=False)
        events = [
            {"choices": [{"delta": {"reasoning_content": "plan"}}]},
            {"choices": [{"delta": {"content": "an"}}]},
            {"choices": [{"delta": {"content": "swer"}, "finish_reason": "stop"}],
             "timings": dict(prompt_n=44, cache_n=0, predicted_n=3, prompt_ms=20, predicted_ms=15,
                             prompt_pause_ms=4, predicted_pause_ms=5, decode_passes=1,
                             speculation=dict(passes=1, proposed=1, accepted=1,
                                              mtp_proposed=1, mtp_accepted=1))},
        ]
        lines = [b"data: " + json.dumps(event).encode() for event in events]
        urlopen.return_value = io.BytesIO(b"\n".join(lines + [b"data: [DONE]"]))
        row = measure(args, "short", 7, 0, threading.Barrier(1))
        body = urlopen.call_args.args[0].data
        self.assertEqual(row["request_sha256"], hashlib.sha256(body).hexdigest())
        self.assertEqual(row["sha256"], hashlib.sha256(b"plananswer").hexdigest())
        self.assertEqual(row["answer_sha256"], hashlib.sha256(b"answer").hexdigest())
        self.assertEqual((row["prefill_tps"], row["active_prefill_tps"]), (2200, 2750))
        self.assertAlmostEqual(row["decode_tps"], 2000 / 15)
        self.assertEqual(row["active_decode_tps"], 200)
        self.assertEqual(row["tokens_per_pass"], 2)
        self.assertEqual(row["decode_pass_ms"], 15)
        self.assertEqual(row["speculation"]["mtp_accepted"], 1)

    def test_pass_counts_include_source_and_neural_drafts(self):
        spec = dict(passes=2, proposed=5, accepted=3, mtp_proposed=2, mtp_accepted=1)
        timing = dict(predicted_n=8, predicted_ms=42, decode_passes=4, speculation=spec)
        self.assertEqual(draft_metrics(timing), dict(decode_passes=4, speculation=spec,
                                                     tokens_per_pass=1.75, decode_pass_ms=10.5))
        with self.assertRaisesRegex(RuntimeError, "acceptance counts"):
            draft_metrics(dict(timing, predicted_n=9))

    def test_single_token_response_and_missing_draft_counters(self):
        self.assertEqual(draft_metrics(dict(predicted_n=1)), {})
        spec = dict(passes=0, proposed=0, accepted=0, mtp_proposed=0, mtp_accepted=0)
        timing = dict(predicted_n=1, predicted_ms=0, decode_passes=0, speculation=spec)
        row = draft_metrics(timing)
        self.assertIsNone(row["tokens_per_pass"])
        self.assertIsNone(row["decode_pass_ms"])

    def test_cooling_rates_for_old_servers_and_one_token_cache_hits(self):
        timing = dict(prompt_n=0, predicted_n=1, prompt_ms=1, predicted_ms=0)
        self.assertEqual(cooling_rates(timing), {})
        timing.update(prompt_pause_ms=0, predicted_pause_ms=0)
        self.assertEqual(cooling_rates(timing), dict(prefill_pause_ms=0, decode_pause_ms=0,
                                                   active_prefill_tps=None, active_decode_tps=None))
        for pause in (-1, 2, None):
            with self.assertRaisesRegex(RuntimeError, "cooling time"):
                cooling_rates(dict(timing, prompt_pause_ms=pause))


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

    @patch("replay.time.monotonic", side_effect=[100, 103, 108])
    @patch("replay.replay")
    def test_fixed_queue_reports_wall_rate_and_complete_trigger_totals(self, replay, clock):
        self.args.duration_s, self.args.rounds, self.args.cases = None, 2, ["queue"]
        key = "thermal_pause_by_trigger_s"
        replay.side_effect = [
            dict(requests=[dict(generated=count, cached=0)], thermal_pause_s=hold + 0.25,
                 usage={key: dict(junction=hold, mem=0.25)})
            for count, hold in [(230, 0), (410, 1)]
        ]
        rows = run_series(self.args, None)
        summary = sustained(rows)
        self.assertEqual(summary["combined_tps"], 80)
        self.assertEqual(summary[key], dict(junction=1, mem=0.5))
        del rows[-1]["usage"][key]["mem"]
        self.assertNotIn(key, sustained(rows))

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
    def test_prefix_usage_reports_deltas_and_current_bytes(self):
        before = dict(host_prefix_stores=3, host_prefix_hits=1, host_prefix_bytes=10)
        after = dict(host_prefix_stores=5, host_prefix_hits=2, host_prefix_bytes=8,
                     prefix_cache_bytes=15)
        result = usage(before, after)
        self.assertEqual(result["host_prefix_stores"], 2)
        self.assertEqual(result["host_prefix_hits"], 1)
        self.assertEqual(result["host_prefix_bytes"], 8)
        self.assertEqual(result["prefix_cache_bytes"], 15)

    def test_cooling_deltas_only_use_available_monotonic_counters(self):
        key = "thermal_pause_by_trigger_s"
        before = {key: dict(cpu=1, mem=0.25, junction=2)}
        after = {key: dict(cpu=1, mem=0.75, junction=1, quiet=3)}
        self.assertEqual(usage(before, after)[key], dict(cpu=0, mem=0.5))
        self.assertNotIn(key, usage({}, after))
        self.assertNotIn(key, usage(before, {}))

    def test_usage_counts_deltas_and_keeps_current_limits(self):
        old = dict(process_cpu_s=2.5, expert_bytes=200, vram_experts=42)
        new = dict(process_cpu_s=3.25, expert_bytes=800, vram_experts=38, busy_cache=True,
                   cpu_workers=6, long_prefill_cpu_rows=384, mtp=True, mtp_vocab=65536, mtp_adaptive=True,
                   gpu_pacing=dict(junction_c=90, prefill_junction_c=86, stop_c=95))
        phase = usage(old, new)
        self.assertEqual(phase["process_cpu_s"], 0.75)
        self.assertEqual(phase["expert_bytes"], 600)
        self.assertEqual(phase["vram_experts"], 38)
        self.assertEqual(phase["cpu_workers"], 6)
        self.assertEqual(phase["long_prefill_cpu_rows"], 384)
        self.assertEqual(phase["gpu_pacing"], new["gpu_pacing"])
        for key in ("mtp", "mtp_vocab", "mtp_adaptive"):
            self.assertEqual(phase[key], new[key])
            self.assertIsNone(usage({}, old)[key])
        self.assertIsNone(usage({}, old)["gpu_pacing"])
        self.assertIs(phase["busy_cache"], True)

    def test_missing_and_reset_counters_do_not_look_like_savings(self):
        new = dict(process_cpu_s=0, expert_bytes=0, kv_spill_written_bytes=0, kv_staged_bytes=0)
        old = dict(process_cpu_s=5, expert_bytes=900, kv_spill_written_bytes=30, kv_staged_bytes=60)
        for before in ({}, old):
            for key in new:
                self.assertIsNone(usage(before, new)[key])
                self.assertEqual(usage(new, new)[key], 0)

    def test_kv_traffic_remains_visible_after_the_session_is_released(self):
        before = dict(kv_spill_written_bytes=30, kv_staged_bytes=60)
        after = dict(kv_spill_written_bytes=230, kv_staged_bytes=660,
                     kv_spill_gib=8, kv_window=32, kv_spill_bytes=0, kv_index_bytes=0)
        sample = usage(before, after)
        self.assertEqual(sample["kv_spill_written_bytes"], 200)
        self.assertEqual(sample["kv_staged_bytes"], 600)
        for key in ("kv_spill_gib", "kv_window", "kv_spill_bytes", "kv_index_bytes"):
            self.assertEqual(sample[key], after[key])

    def test_pass_medians_skip_single_tokens_and_omit_legacy_runs(self):
        requests = [dict(first_ms=10, visible_ms=10, prefill_tps=5000, decode_tps=None,
                         cached=0, tokens_per_pass=t, decode_pass_ms=m)
                    for t, m in [(2, 13), (None, None), (1, 11)]]
        episode = dict(case="clients", run=1, combined_tps=100, elapsed_s=1,
                       thermal_pause_s=0, last_start_ms=900, requests=requests,
                       usage=dict(process_cpu_s=1, expert_bytes=10))
        group = summarize([episode], ["clients"])["clients"]
        self.assertEqual(group["tokens_per_pass"], 1.5)
        self.assertEqual(group["decode_pass_ms"], 12)
        del requests[0]["tokens_per_pass"]
        self.assertNotIn("decode_pass_ms", summarize([episode], ["clients"])["clients"])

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
