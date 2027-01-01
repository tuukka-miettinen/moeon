import io
import json
import unittest
from argparse import Namespace
from unittest.mock import patch

from draft import check_drafting, complete, task
from draft_batch import check_batch, measure
from interleave import log_prompt


def counters(passes, proposed, accepted):
    return dict(passes=passes, proposed=proposed, accepted=accepted,
                mtp_proposed=proposed, mtp_accepted=accepted)


class DraftChecks(unittest.TestCase):
    def test_sampled_replay_only_sends_requested_seed_and_depth(self):
        for depth, seed in [("auto", None), ("auto", 0), ("2", -3)]:
            reply = io.BytesIO(b'{"choices": [{}], "timings": {}}')
            with self.subTest(depth=depth, seed=seed), \
                    patch("urllib.request.urlopen", return_value=reply) as post:
                complete("http://localhost", "hello", depth, 128, 10, temperature=0.7, seed=seed)
                body = json.loads(post.call_args.args[0].data)
                self.assertEqual(body["temperature"], 0.7)
                self.assertEqual("seed" in body, seed is not None)
                self.assertEqual(body.get("seed"), seed)
                self.assertEqual("moeon_mtp_depth" in body, depth != "auto")
                if depth != "auto":
                    self.assertEqual(body["moeon_mtp_depth"], int(depth))

    @patch("draft_batch.idle", return_value={})
    @patch("draft_batch.complete", return_value=({"cache_n": 12, "prompt_n": 5}, "same"))
    def test_prefill_is_reported_separately_from_a_draft_mismatch(self, _complete, _idle):
        args = Namespace(base="unused", clients=2, cases=["rust"], depths=["2"], tokens=8, timeout=1)
        with self.assertRaisesRegex(RuntimeError, "rust at depth 2.*12 cached and 5 fresh"):
            measure(args, {"rust": "unused"}, {"rust": "same"}, 0)

    def test_fixed_fallback_only_limits_automatic_proposals(self):
        spec = counters(2, 5, 2)
        check_drafting("auto", 4, 2, spec)
        check_drafting("3", 4, 2, spec, adaptive=False)
        with self.assertRaisesRegex(RuntimeError, "inconsistent draft counters"):
            check_drafting("auto", 4, 2, spec, adaptive=False)

    def test_multi_client_can_skip_automatic_but_never_fake_proposals(self):
        check_drafting("auto", 127, 127, counters(0, 0, 0), allow_skip=True)
        with self.assertRaises(RuntimeError):
            check_drafting("auto", 127, 127, counters(1, 0, 0), allow_skip=True)

    def test_overlapping_drafts_share_target_batches_but_keep_their_own_guesses(self):
        before = dict(requests=4, passes=12, speculation=counters(2, 4, 2), thermal_pause_s=0)
        after = dict(requests=7, passes=19, speculation=counters(6, 11, 6), thermal_pause_s=0,
                     max_packed=3)
        rows = [dict(decode_passes=7, speculation=counters(0, 0, 0)),
                dict(decode_passes=5, speculation=counters(3, 5, 2)),
                dict(decode_passes=5, speculation=counters(2, 2, 2))]
        self.assertEqual(check_batch(before, after, rows)["speculation"], counters(4, 7, 4))
        for change in (dict(requests=8), dict(passes=29), dict(passes=18),
                       dict(speculation=counters(4, 11, 6)), dict(speculation=counters(8, 11, 6)),
                       dict(speculation=counters(6, 11, 5)), dict(speculation=counters(6, 10, 6))):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                check_batch(before, dict(after, **change), rows)

    def test_long_history_replaces_only_the_retrieval_question(self):
        messages, code = log_prompt(418023, 131072)
        log, question = messages[0]["content"].rsplit("\n", 1)
        text = task("review", 131072, 418023)
        self.assertIn("build approval code = " + code, text)
        self.assertEqual(text, log + "\n" + task("review"))
        self.assertNotIn(question, text)

    def test_exact_cache_hit_accounts_for_every_token_after_the_first(self):
        check_drafting("0", 127, 127, counters(0, 0, 0))
        check_drafting("auto", 127, 59, counters(58, 93, 68))
        check_drafting("3", 127, 54, counters(54, 161, 73))
        check_drafting("4", 1, 1, counters(0, 0, 0))
        check_drafting("1", 6, 6, counters(5, 5, 0))

    def test_a_matching_reply_alone_cannot_prove_drafting_ran(self):
        for depth in ("auto", "2"):
            with self.subTest(depth=depth), self.assertRaisesRegex(RuntimeError, "no neural"):
                check_drafting(depth, 127, 127, counters(0, 0, 0))

    def test_rejects_counter_mismatches_and_excess_depth(self):
        for depth, stats in [
                ("0", counters(1, 1, 0)), ("2", counters(1, 3, 0)),
                ("auto", counters(1, 5, 0)), ("3", counters(3, 2, 0)),
                ("1", counters(1, 1, 2)), ("2", counters(1, 1, 1)),
                ("1", dict(counters(1, 1, 0), mtp_proposed=0))]:
            with self.subTest(depth=depth, stats=stats), self.assertRaises(RuntimeError):
                check_drafting(depth, 5, 5, stats)
