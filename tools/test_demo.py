"""Verify that the two-client demo detects wrong answers and missed cache hits."""
from concurrent.futures import Future
from threading import Event
import unittest
from unittest.mock import patch

from demo import demo, wait_for_prefill
from interleave import log_prompt


class Demo(unittest.TestCase):
    def replay(self, *, reuse=16128, correct=True, suffix=None):
        length = 16360
        marker = 123456
        messages, code = log_prompt(marker, length)
        tool_done = Event()

        def answer(base, **params):
            prompt = params["messages"]
            if prompt == messages:
                self.assertTrue(tool_done.wait(timeout=3))
                return dict(content=code), dict(finish="stop", cache_n=0, prompt_n=length,
                                                first_visible_ms=3010)
            self.assertEqual(prompt[0]["content"].rsplit("\n", 1)[0],
                             messages[0]["content"].rsplit("\n", 1)[0])
            return dict(content="PASS-" + (suffix or code)), dict(
                finish="stop", cache_n=reuse, prompt_n=237, first_visible_ms=95)

        def agent(*args):
            tool_done.set()
            return dict(correct=correct, call=dict(first_visible_ms=130),
                        resume=dict(first_visible_ms=230))

        sessions = [dict(prompt=length, generated=0)]
        with patch("demo.get", return_value=dict(sessions=sessions)), \
                patch("demo.idle", side_effect=[dict(thermal_pause_s=x) for x in (2, 2.125)]), \
                patch("demo.complete", side_effect=answer), patch("demo.run", side_effect=agent):
            return demo("unused", marker, length)

    def test_records_the_visible_response_and_reuse(self):
        result = self.replay()
        self.assertEqual(result["read_file_ms"], 130)
        self.assertTrue(result["tool_answer_verified"])
        self.assertEqual(result["tool_answer_first_text_ms"], 230)
        self.assertEqual(result["edit_answer"], "PASS-" + result["log_answer"])
        self.assertEqual(result["edit_reused"], 16128)
        self.assertEqual(result["cooling_ms"], 125)

    def test_wrong_code_and_cache_miss_fail(self):
        for kwargs in (dict(reuse=0), dict(correct=False), dict(suffix="wrong")):
            with self.subTest(kwargs=kwargs), self.assertRaises(RuntimeError):
                self.replay(**kwargs)

    def test_finished_log_cannot_count_as_overlap(self):
        done = Future()
        done.set_result(None)
        with self.assertRaisesRegex(RuntimeError, "no concurrent prefill"):
            wait_for_prefill("unused", done, 16360)
