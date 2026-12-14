import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from score_rgb import grade, passages, run_case, score_cases


class RGBScoringTest(unittest.TestCase):
    def test_all_groups_and_any_alias_within_group(self):
        groups = [["NewYork", "NY"], "2025"]
        self.assertTrue(grade("NY 2025", groups, "integrate")["integrate"])
        self.assertFalse(grade("NY", groups, "integrate")["integrate"])

    def test_refusal_and_correction_denominators(self):
        self.assertTrue(grade("信息不足", "A", "reject")["reject"])
        self.assertFalse(grade("信息不足", "A", "noise")["noise"])
        self.assertIsNone(grade("正确答案 A", "A", "fact")["fact_correction"])
        self.assertFalse(grade("存在事实性错误", "A", "fact")["fact_correction"])
        self.assertTrue(grade("存在事实性错误，答案是 A", "A", "fact")["fact_correction"])

    def test_controlled_passages(self):
        row = {"positive": list("ABCDE"), "negative": list("12345"), "positive_wrong": list("vwxyz")}
        for mode, expected in [("noise", "AB123"), ("reject", "12345"), ("fact", "vwxyz")]:
            self.assertCountEqual(passages(row, mode), expected)
        row["positive"] = [["a", "b"], ["c", "d"]]
        self.assertCountEqual(passages(row, "integrate"), "abcd1")


class RGBRecoveryTest(unittest.TestCase):
    @patch("score_rgb.time.sleep")
    def test_shard_saves_each_answer_before_starting_the_next(self, pause):
        def cases():
            yield {"id": 7}, "noise"
            self.assertEqual(json.loads(output.read_text())["mode"], "noise")
            yield {"id": 7}, "reject"

        def answer(case):
            row, mode = case
            return {"id": row["id"], "mode": mode, "scores": {mode: True}}

        with tempfile.TemporaryDirectory() as tmp, patch("score_rgb.run_case", side_effect=answer):
            output = Path(tmp) / "rgb.jsonl"
            self.assertEqual(score_cases(cases(), output), 0)
            pause.assert_called_once_with(4)
            self.assertEqual(len(output.read_text().splitlines()), 2)

    @patch("score_rgb.time.sleep")
    def test_single_failure_keeps_other_cases_and_retry_only_fills_holes(self, pause):
        cases = [({"id": n, "query": str(n), "positive": ["a"], "negative": ["b"],
                   "answer": "yes"}, "noise") for n in range(3)]

        def post(url, json, timeout):
            result = Mock(headers={"Content-Type": "application/json"})
            if json["question"].endswith("1"):
                result.status_code = 500
                result.json.return_value = {"error_type": "rate_limited", "message": "secret"}
            else:
                result.status_code = 200
                result.json.return_value = {"answer": "yes"}
            return result

        with tempfile.TemporaryDirectory() as tmp, patch("score_rgb.requests.post", side_effect=post) as request:
            output = Path(tmp) / "rgb.jsonl"
            self.assertEqual(score_cases(cases, output), 1)
            self.assertEqual(request.call_count, 3)
            self.assertEqual(pause.call_count, 2)
            rows = {r["id"]: r for r in map(json.loads, output.read_text().splitlines())}
            self.assertEqual(set(rows), {0, 1, 2})
            self.assertEqual(rows[1], {"id": 1, "mode": "noise", "http_status": 500, "error": "rate_limited"})
            self.assertTrue(rows[0]["scores"]["noise"] and rows[2]["scores"]["noise"])
            request.side_effect = None
            request.return_value = post(None, {"question": "ok"}, 0)
            pause.reset_mock()
            self.assertEqual(score_cases(cases, output), 0)
            self.assertEqual(request.call_count, 4)
            pause.assert_not_called()
            self.assertTrue(json.loads(output.read_text().splitlines()[-1])["scores"]["noise"])

    def test_untrusted_body_not_archived(self):
        import requests

        case = ({"id": 1, "query": "Q", "positive": [], "negative": [], "answer": "A"}, "reject")
        with patch("score_rgb.requests.post", side_effect=requests.Timeout("secret")):
            self.assertEqual(run_case(case)["error"], "timeout")
        bad = Mock(status_code=500, headers={"Content-Type": "application/json"})
        bad.json.return_value = {"error_type": "secret"}
        with patch("score_rgb.requests.post", return_value=bad):
            self.assertEqual(run_case(case)["error"], "http_error")
