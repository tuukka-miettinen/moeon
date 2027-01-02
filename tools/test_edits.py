"""Run with python3 -B tools/test_edits.py. No server required."""
import copy
import json
import unittest

from edits import EXPECTED, REPLACEMENTS, SOURCE, check, request


class EditTest(unittest.TestCase):
    def setUp(self):
        func = dict(name="write_file", arguments=json.dumps({"content": EXPECTED}))
        self.choice = dict(finish_reason="tool_calls", message=dict(tool_calls=[
            dict(id="id_one", type="function", function=func)]))

    def test_exact_bytes(self):
        ok, digest = check(self.choice)
        self.assertTrue(ok)
        reply = copy.deepcopy(self.choice)
        reply["message"]["tool_calls"][0]["id"] = "different_call_id"
        self.assertEqual(check(reply), (True, digest))
        function = reply["message"]["tool_calls"][0]["function"]
        for content in [SOURCE, EXPECTED.rstrip(), "\n" + EXPECTED]:
            function["arguments"] = json.dumps({"content": content})
            self.assertFalse(check(reply)[0])
        function["arguments"] = "{"
        self.assertFalse(check(reply)[0])

    def test_two_replacements(self):
        body = request("replacements", True, 384)
        self.assertEqual(body["messages"][-1]["content"], SOURCE)
        self.assertEqual(body["tool_choice"]["function"]["name"], "edit")
        self.assertEqual(len(REPLACEMENTS), 2)
        fn = self.choice["message"]["tool_calls"][0]["function"]
        fn["name"] = "edit"
        for edits in [REPLACEMENTS, REPLACEMENTS[::-1], REPLACEMENTS[:1]]:
            fn["arguments"] = json.dumps(dict(path="request.py", edits=edits))
            self.assertEqual(check(self.choice, "replacements")[0], edits == REPLACEMENTS)
            self.assertFalse(check(self.choice)[0])

    def test_one_complete_call(self):
        self.choice["finish_reason"] = "length"
        self.assertFalse(check(self.choice)[0])
        self.choice["finish_reason"] = "tool_calls"
        calls = self.choice["message"]["tool_calls"]
        calls.append(calls[0])
        self.assertFalse(check(self.choice)[0])
        calls.clear()
        self.assertFalse(check(self.choice)[0])

    def test_prompt_forms(self):
        def read(case):
            return request(case, True, 384)["messages"][-1]["content"]
        self.assertEqual(read("raw"), SOURCE)
        self.assertEqual(json.loads(read("nested"))["content"], read("numbered"))
        self.assertTrue(read("numbered").startswith("   1 | def check_update"))
        self.assertEqual(request("nested", False, 384)["messages"],
                         request("nested", True, 384)["messages"])


if __name__ == "__main__":
    unittest.main()
