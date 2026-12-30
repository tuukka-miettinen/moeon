"""Client checks for overlapping image and text work."""
import io
import json
import threading
import unittest
from argparse import Namespace
from unittest.mock import patch

from draft import LONG_CASE, task
from interleave import stream


class ConcurrentRequests(unittest.TestCase):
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
