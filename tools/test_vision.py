"""Fixture and validation checks for images after a shared text transcript."""
import unittest
from argparse import Namespace
from unittest.mock import patch

from vision import log_prompt, solid, with_history


class ImageHistory(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(base="unused", marker=418023, history=8192, reuse_history=True)
        self.log, self.code = log_prompt(self.args.marker, self.args.history)
        self.calls = []
        self.change = lambda i, response: None
        self.enterContext(patch("vision.get", return_value={"max_ctx": 16384}))
        self.enterContext(patch("vision.idle", side_effect=[dict(vision=True, mtp=True, image_projections=n)
                                                         for n in (1, 3)]))
        self.prime = self.enterContext(patch("vision.prime", return_value={"cache_n": self.args.history}))
        self.enterContext(patch("vision.post", side_effect=self.respond))

    def respond(self, _base, content, tokens, depth, *, timeout):
        self.assertEqual(content[0]["text"], self.log[0]["content"].rsplit("\n", 1)[0] + "\n")
        self.assertIn("six-digit", content[2]["text"])
        color = {solid((255, 0, 0)): "RED", solid((0, 0, 255)): "BLUE"}[content[1]["image_url"]["url"]]
        i = len(self.calls)
        self.calls.append((color, depth))
        guesses = 2 if depth else 0
        spec = dict(passes=int(bool(depth)), proposed=guesses, accepted=guesses,
                    mtp_proposed=guesses, mtp_accepted=guesses)
        cached = 7936 if i < 2 else 8272
        reply = dict(choices=[dict(message=dict(content=f"{color}-{self.code}"), finish_reason="stop")],
                     timings=dict(cache_n=cached, prompt_n=8272 - cached, predicted_n=5,
                                  decode_passes=4 - guesses, speculation=spec),
                     usage=dict(prompt_tokens_details=dict(image_tokens=72)))
        self.change(i, reply)
        return reply

    def test_alternates_pixels_and_verification(self):
        result = with_history(self.args)
        self.prime.assert_called_once_with(self.args, reuse=True)
        self.assertEqual(self.calls, [("RED", 0), ("BLUE", 3), ("RED", 3), ("BLUE", 0)])
        self.assertEqual(result["projections"], 2)
        self.assertEqual(len({r["reply_sha256"] for r in result["replies"]}), 2)

    def test_rejects_stale_picture(self):
        def stale(i, reply):
            if i == 1:
                reply["choices"][0]["message"]["content"] = f"RED-{self.code}"
        self.change = stale
        with self.assertRaisesRegex(RuntimeError, "incorrect image or code"):
            with_history(self.args)

    def test_rejects_partial_repeat(self):
        def partial(i, reply):
            if i == 2:
                reply["timings"].update(cache_n=7936, prompt_n=336)
        self.change = partial
        with self.assertRaisesRegex(RuntimeError, "complete prefix hit"):
            with_history(self.args)
