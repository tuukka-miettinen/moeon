import unittest

from draft import check_drafting, task
from interleave import log_prompt


def counters(passes, proposed, accepted):
    return dict(passes=passes, proposed=proposed, accepted=accepted,
                mtp_proposed=proposed, mtp_accepted=accepted)


class DraftChecks(unittest.TestCase):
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
