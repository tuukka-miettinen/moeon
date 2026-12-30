"""Client checks for overlapping image and text work."""
import io
import json
import threading
import unittest
from argparse import Namespace
from unittest.mock import patch

from branches import branch
from draft import LONG_CASE, task
from interleave import check_history, log_prompt, prime, stream


class ConcurrentRequests(unittest.TestCase):
    def test_long_log_extension_keeps_the_approval_code_in_place(self):
        warm, code = log_prompt(418023, 32768)
        long, expected = log_prompt(418023, 49152, 32768)
        prefix = warm[0]["content"].rsplit("\n", 2)[0]
        self.assertIn(f"build approval code = {code}", prefix)
        self.assertEqual(expected, code)
        self.assertTrue(long[0]["content"].startswith(prefix + "\njob "))
        self.assertEqual(long[0]["content"].count("build approval code ="), 1)

    def test_history_must_be_reused_to_the_last_checkpoint(self):
        check_history(0, 0)
        check_history(32768, 32512)
        check_history(32769, 32512)
        for cached in (0, 32256, 32769):
            with self.subTest(cached=cached), self.assertRaises(RuntimeError):
                check_history(32768, cached)

    @patch("branches.complete")
    def test_sibling_answer_or_uncached_replay_cannot_pass(self, complete):
        args = Namespace(base="http://example.invalid", history=65536, length=65792)
        timing = dict(cache_n=65280, prompt_n=514, finish="stop")
        barrier = threading.Barrier(1)

        def result(text, **overrides):
            complete.return_value = (dict(content=text), dict(timing, **overrides))
            return branch(args, "prefix", "426871", barrier, 1)

        self.assertTrue(result("B-426871")["correct"])
        self.assertIn("uppercase letter B", complete.call_args.kwargs["messages"][0]["content"])
        self.assertTrue(result("B-426871", cache_n=65792)["correct"])
        self.assertTrue(result("B-426871", cache_n=65795, prompt_n=16)["correct"])
        self.assertTrue(result("B-426871", cache_n=65811, prompt_n=0)["correct"])
        self.assertTrue(result("B-426871", shared_n=480)["correct"])
        for shared in (-1, 514, 515):
            with self.subTest(shared=shared), self.assertRaises(RuntimeError):
                result("B-426871", shared_n=shared)
        self.assertFalse(result("A-426871")["correct"])
        self.assertFalse(result("B-426871", finish="length")["correct"])
        for cached in (0, 66048):
            with self.subTest(cached=cached), self.assertRaises(RuntimeError):
                result("B-426871", cache_n=cached)

    @patch("interleave.complete")
    def test_priming_needs_a_cold_prompt_and_correct_answer(self, complete):
        args = Namespace(base="http://example.invalid", marker=418023, history=32768)
        timing = dict(cache_n=0, prompt_n=args.history, finish="stop")
        complete.return_value = (dict(content="426871"), timing)
        self.assertEqual(prime(args), timing)
        for text, stats in [("123456", timing), ("426871", dict(timing, cache_n=1)),
                            ("426871", dict(timing, finish="length"))]:
            complete.return_value = (dict(content=text), stats)
            with self.assertRaises(RuntimeError):
                prime(args)

    @patch("interleave.complete")
    def test_reusing_history_requires_a_recent_hit_and_the_same_length(self, complete):
        args = Namespace(base="http://example.invalid", marker=418023, history=32768)
        for cached in (32512, 32768):
            stats = dict(cache_n=cached, prompt_n=args.history - cached, finish="stop")
            complete.return_value = (dict(content="426871"), stats)
            self.assertEqual(prime(args, reuse=True), stats)
            with self.assertRaises(RuntimeError):
                prime(args)
        for cached, fresh in [(0, 32768), (32256, 512), (32768, 1)]:
            stats = dict(cache_n=cached, prompt_n=fresh, finish="stop")
            complete.return_value = (dict(content="426871"), stats)
            with self.assertRaises(RuntimeError):
                prime(args, reuse=True)

    def test_long_draft_prompt_is_opt_in(self):
        long = task(LONG_CASE)
        self.assertEqual(long.count("\njob "), 2480)
        self.assertIn("job retriever", long)
        self.assertNotIn("job 000000", task("rust"))

    @patch("interleave.get")
    @patch("interleave.urllib.request.urlopen")
    def test_image_first_waits_for_admission_and_checks_the_color(self, urlopen, status):
        def result(text):
            event = dict(choices=[dict(delta={"content": text}, finish_reason="stop")],
                         timings=dict(prompt_n=3097, cache_n=0))
            return io.BytesIO(b"data: " + json.dumps(event).encode() + b"\ndata: [DONE]\n")

        args = Namespace(base="http://example.invalid", marker=42, tokens=32,
                         length=3097, image=True, long_first=True)
        started = threading.Event()
        status.return_value = {"sessions": [dict(prompt=args.length, generated=0)]}
        urlopen.side_effect = [result("login"), result("Blue."), result("Red.")]
        self.assertTrue(stream(args, started, True)["correct"])
        self.assertTrue(started.is_set())
        self.assertTrue(stream(args, started, False)["correct"])
        body = json.loads(urlopen.call_args.args[0].data)
        image, question = body["messages"][0]["content"]
        self.assertTrue(image["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertNotIn("blue", question["text"].lower())
        self.assertFalse(stream(args, started, False)["correct"])
