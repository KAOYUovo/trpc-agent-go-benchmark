import unittest
from score_rgb import grade, passages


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
