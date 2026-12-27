import io
import json
import unittest
from unittest.mock import patch

import sampling


def row(trial, tokens=11, ms=50):
    return dict(trial=trial, temperature=0.6, seed=69, prompt="rust", output_tokens=tokens,
                predicted_ms=ms, wall=1.5, cooling_s=0.1, message_sha256="hash")


class TestSampling(unittest.TestCase):
    def test_pools_intervals_after_first(self):
        r = sampling.summarize([row(1, 21, 100), row(2, 31, 400)])[0]
        self.assertEqual(r["decode_tok_s"], 100)
        self.assertEqual(r["requests"], 2)
        self.assertEqual(r["wall_s"], 3)
        self.assertIsNone(sampling.summarize([row(1, 1, 0)])[0]["decode_tok_s"])

    def test_compares_like_for_like_in_any_order(self):
        a, b = row(1), row(2)
        self.assertEqual(sampling.compare([a, b], [b, a])["matches"], 2)
        self.assertEqual(sampling.compare([a], [dict(a, output_tokens=10)])["matches"], 0)
        self.assertEqual(sampling.compare([a], [dict(a, message_sha256="other")])["matches"], 0)
        with self.assertRaises(ValueError):
            sampling.compare([a], [dict(a, seed=12)])
        with self.assertRaises(ValueError):
            sampling.compare([a, a], [a, a])

    def test_filters_generated_text_and_rejects_other_requests(self):
        payload = dict(choices=[dict(message={"content": "private text"})],
                       usage={"completion_tokens": 2},
                       timings=dict(prompt_n=1, cache_n=0, predicted_n=2, predicted_ms=5,
                                    prompt_ms=20, queue_ms=0))
        data = json.dumps(payload).encode()
        before = dict(requests=1, thermal_pause_s=0)
        after = dict(requests=2, thermal_pause_s=0.5)
        with patch("sampling.idle", side_effect=[before, after, before, dict(after, requests=3)]), \
                patch("urllib.request.urlopen", side_effect=[io.BytesIO(data), io.BytesIO(data)]):
            r = sampling.measure("http://127.0.0.1", "review", 1.0, 47, 2, 1)
            self.assertNotIn("private text", json.dumps(r))
            self.assertEqual(len(r["message_sha256"]), 64)
            self.assertEqual(r["cooling_s"], 0.5)
            with self.assertRaises(RuntimeError):
                sampling.measure("http://127.0.0.1", "review", 1.0, 47, 2, 1)


if __name__ == "__main__":
    unittest.main()
