"""The HTTP timing comparison must reject mismatched or incomplete work."""
import unittest

from compare_replays import check


def fixture():
    options = dict(require_cold=True, repeat_input=False, duration_s=None, cases=["clients"],
                   rounds=1, clients=2, run=5)
    engine = dict(engine="moeon", model="nemochonk", precision_profile="fast", slots=8,
                  max_ctx=65536, configured_experts=4600, vram_experts=4600)
    rows = [dict(client=i, fresh=23, cached=0, finish="length", generated=12,
                 request_sha256=str(i) * 64, sha256=str(i + 2) * 64,
                 answer_sha256=str(i + 4) * 64) for i in range(2)]
    return dict(options=options, engine=engine,
                measurements=[dict(case="clients", run=5, clients=2, requests=rows)])


class CompareReplaysTest(unittest.TestCase):
    def test_pairs_by_client_and_ignores_timing(self):
        candidate = fixture()
        batch = candidate["measurements"][0]
        batch["requests"].reverse()
        batch["elapsed_s"] = 0.1
        self.assertEqual(check(fixture(), candidate), 2)

    def test_rejects_changed_work(self):
        for key, value in (("request_sha256", "e" * 64), ("sha256", "a" * 64),
                           ("answer_sha256", "c" * 64),
                           ("generated", 13), ("finish", "stop"), ("fresh", 19)):
            with self.subTest(key=key):
                candidate = fixture()
                candidate["measurements"][0]["requests"][1][key] = value
                with self.assertRaisesRegex(ValueError, "client 1 differs in " + key):
                    check(fixture(), candidate)

    def test_rejects_invalid_reports_even_if_both_identical(self):
        for key, value in (("cached", 1), ("client", 0), ("sha256", ""), ("finish", None)):
            with self.subTest(key=key):
                report = fixture()
                report["measurements"][0]["requests"][1][key] = value
                with self.assertRaises(ValueError):
                    check(report, report)
        report = fixture()
        report["measurements"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check(report, report)

    def test_rejects_changed_settings(self):
        candidate = fixture()
        candidate["options"]["run"] += 1
        with self.assertRaisesRegex(ValueError, "options"):
            check(fixture(), candidate)
        for profile in ("accurate", "fp32", "standard"):
            candidate = fixture()
            candidate["engine"]["precision_profile"] = profile
            with self.assertRaisesRegex(ValueError, "precision_profile"):
                check(fixture(), candidate)


if __name__ == "__main__":
    unittest.main()
