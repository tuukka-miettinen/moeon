"""Long HTTP replays must distinguish retrieval from prefix reuse."""
import io
import json
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from unittest.mock import patch

from context import check


def response(answer, fresh, cached):
    event = {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}],
             "timings": dict(prompt_n=fresh, cache_n=cached, predicted_n=4,
                             prompt_ms=20, predicted_ms=15),
             "usage": {"completion_tokens": 4}}
    return io.BytesIO(b"data: " + json.dumps(event).encode() + b"\ndata: [DONE]\n")


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(base="http://example.invalid", percent=5, edit=True)
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch("context.idle", return_value=dict(
            thermal_pause_s=0, passes=2, peak_fan_rpm=0, sensors=[])))

    @patch("agents.urllib.request.urlopen")
    @patch("context.fixture", return_value=([dict(role="user", content="abc\ndef")], "882343"))
    def test_long_timeout_is_local_and_both_answers_must_match(self, fixture, urlopen):
        length = (1 << 20) - 256
        urlopen.side_effect = [response("882343", length, 0), response("PASS-882342", 31, length - 32)]
        result = check(self.args, length, 322)
        self.assertTrue(result["initial_correct"])
        self.assertTrue(result["edit"]["reused"])
        self.assertFalse(result["correct"])
        for call in urlopen.call_args_list:
            self.assertGreater(call.kwargs["timeout"], 1200)
            body = json.loads(call.args[0].data)
            self.assertNotIn("timeout", body)
            self.assertEqual(body["reasoning_effort"], "none")

    @patch("agents.urllib.request.urlopen")
    def test_correct_edit_requires_reuse(self, urlopen):
        for cached in (0, 256):
            with self.subTest(cached=cached):
                urlopen.side_effect = [response("101777", 512, 0),
                                       response("PASS-101777", 516 - cached, cached)]
                result = check(self.args, 512, 1)
                self.assertTrue(result["initial_correct"])
                self.assertTrue(result["edit"]["correct"])
                self.assertEqual(result["edit"]["reused"], bool(cached))
                self.assertEqual(result["correct"], bool(cached))
                self.assertEqual(urlopen.call_args.kwargs["timeout"], 600)
