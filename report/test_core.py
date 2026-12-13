import json
import tempfile
import unittest
from pathlib import Path

import build_report as report


class CoreReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = dict(suite="core-9", build_num="1", model="test", skillcraft_commit="s", tau2_commit="t",
                         gaia_dataset="subset", gaia_commit="g", locomo_commit="l")
        modes = {k: {"total": 1, "passed": 1, "score": 1} for k in report.MODE_NAMES}
        rows = {"toolsearch.mode_" + k: [["one", "", True]] for k in modes}
        rows.update({"activationbench.static": [["task", "1", False]],
                     "activationbench.dynamic": [["task", "1", True]],
                     "anthropic_skills.agent_suite": [["deck", "composed", False]]})
        self.write("go-benchmarks-report", {
            "benchmarks": {
                "toolsearch": {"modes": modes},
                "activationbench": {"tasks": 1, "runs": 1, "static_pass_rate": 0, "dynamic_pass_rate": 1,
                                    "static_tokens": 400, "dynamic_tokens": 100},
                "anthropic_skills": {"agent_execution": "completed", "agent_suite": "failed", "tool_suite": "passed"}},
            "case_outcomes": rows})
        self.write("knowledge-zh-final", {
            "samples": 100, "controlled_runs": 101, "controlled_graded": 100,
            "rgb": {"integrate": {"passed": 85, "total": 100}}, "coverage_ok": False,
            "controlled_failures": [{"id": "x", "mode": "noise", "shard": "shard-1", "error": "timeout"}]})
        self.write("memory-final", {"coverage_ok": True, "sample_ids": ["s/q"], "questions": 1,
                                    "graded_questions": 1, "expected_questions": 1, "empty_answers": 1,
                                    "answer_max_tokens": 256, "empty_at_limit": 1, "empty_known_usage": 1,
                                    "official_score": 0})
        self.lme(False)
        self.write("skillcraft-final", {
            "expected_tasks": 3, "baseline_tasks": 3, "evolution_tasks": 3,
            "baseline_pass_rate": 100 / 3, "evolution_pass_rate": 100 / 3, "coverage_ok": True,
            "baseline_score": 70, "evolution_score": 69,
            "case_outcomes": {"skillcraft.baseline_pass": [["a", "s1", True], ["b", "s2", False], ["c", "", None]],
                              "skillcraft.evolution_pass": [["a", "s1", False], ["b", "s2", True], ["c", "", False]]},
            "arm_counts": {"baseline": {"passed_tasks": 1, "graded_tasks": 2, "ungraded_tasks": 1},
                           "evolution": {"passed_tasks": 1, "graded_tasks": 3, "ungraded_tasks": 0}},
            "token_usage": {"baseline": {"total": 100, "observed": 3},
                            "evolution": {"total": 110, "reviewer": 6, "observed": 3}}})
        self.write("tau-final", {"valid_simulations": 3, "simulations": 4, "expected_simulations": 4,
                                 "scored_tasks": 2, "avg_reward": .67, "pass_hat_ks": {"1": .75},
                                 "infra_error_count": 1, "coverage_ok": True})
        self.gaia()

    def write(self, stem, data):
        path = self.root / stem / ("gaia/report.json" if stem == "gaia" else "summary.json")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def lme(self, complete, limit=256):
        data = {"cases": 2, "answers": 6, "expected_cases": 2, "paired": 2 if complete else 1,
                "judge_model": "judge", "judge_max_tokens": limit, "coverage_ok": complete,
                "sample_ids": ["id1", "id2"], "errors": 0 if complete else 1}
        for mode in report.LME_MODE:
            data[mode] = {"accuracy": .5, "correct_count": 1, "graded_count": 2}
        if not complete:
            data["summary"] = {"accuracy": 1, "correct_count": 1, "graded_count": 1, "missing": {"empty": 1}}
        self.write("summary-lme-final", data)

    def gaia(self, scorer="official", passed=False):
        self.write("gaia", {"total": 1, "scorer": scorer, "accuracy": 100 if passed else 0, "passed": int(passed),
                            "graded_cases": 1, "timed_out": 0 if passed else 1,
                            "case_outcomes": {"gaia.accuracy": [["same", "1", passed]]}})

    def card(self, previous=None):
        return report.build_scorecard(self.root, previous, dict(self.meta, build_num="2" if previous else "1"), 2)

    def test_coverage_and_real_zero(self):
        card = self.card()
        benches = report.bench_lookup(card)
        self.assertEqual(card["conclusions"]["counts"], dict(complete=5, partial=2, blocked=2))
        self.assertEqual(benches["summary-lme"]["coverage_counts"], dict(ran=6, graded=5, planned=6))
        self.assertIsNone(benches["summary-lme"]["overview"]["value"])
        self.assertIsNone(benches["knowledge-zh"]["overview"]["value"])
        self.assertEqual(benches["memory-locomo"]["overview"]["display"], "0.000")
        self.assertEqual(benches["gaia"]["overview"]["display"], "0%")
        self.assertEqual(benches["tau-retail"]["overview"]["display"], "75.00%")
        self.assertEqual(benches["gaia"]["issues"], ["超时 1 题"])
        for out in (report.render_html(card), report.render_markdown(card)):
            self.assertNotIn("整体稳定", out)
            for text in ("5 项评分完整", "2 项部分有效", "2 项待补评", "85 / 100", "1 题超时", "75.00%", "裁判空答"):
                self.assertIn(text, out)
        rendered = report.render_html(card)
        self.assertNotIn('class="column prior"', rendered)
        self.assertEqual(rendered.count('class="column current"'), 7)

    def test_group_effects_exclude_missing_labels(self):
        benches = report.bench_lookup(self.card())
        self.assertEqual(benches["activationbench"]["token_change_percent"], -75)
        skill = benches["skillcraft"]
        self.assertEqual((skill["token_change_percent"], skill["quality_change"], skill["paired"]), (10, -1, 2))
        self.assertEqual(skill["pairs"]["gained"], [("b", "s2")])
        self.assertEqual(skill["pairs"]["lost"], [("a", "s1")])
        self.assertEqual(skill["pairs"]["ungraded"], [("c", "")])

    def test_only_comparable_complete_results_get_previous_bars(self):
        self.lme(True)
        first = self.card()
        self.gaia(passed=True)
        card = self.card(first)
        self.assertEqual(card["conclusions"]["comparable"], 6)
        self.assertEqual(card["conclusions"]["improvements"], ["gaia.accuracy"])
        self.assertIn("0% → 100%", card["conclusions"]["verdict"])
        self.assertIn("基线 #1", report.render_markdown(card))
        self.assertEqual(report.render_html(card).count('class="column prior"'), 6)
        self.gaia("different", True)
        self.lme(True, 10)
        first["benchmarks"][4]["sample_ids"] = ["other"]
        card = self.card(first)
        for key in ("summary-lme", "memory-locomo", "gaia"):
            self.assertIsNone(report.bench_lookup(card)[key]["overview"]["previous"])
        self.assertNotIn("gaia.accuracy", card["case_comparison"]["groups"])

    def test_complete_rgb_uses_named_controlled_score(self):
        self.write("knowledge-zh-final", {
            "controlled_runs": 800, "controlled_graded": 800, "samples": 500, "retrieval_graded": 485,
            "coverage_ok": True, "rgb": {k: {"total": n, "passed": n if k == "noise" else 0}
                                        for k, n in [("noise", 300), ("reject", 300), ("integrate", 100),
                                                     ("fact_detection", 100)]}})
        rgb = report.bench_lookup(self.card())["knowledge-zh"]
        self.assertEqual(rgb["overview"]["display"], "100%")
        self.assertEqual(rgb["counts"][1]["graded_count"], 485)

    def test_no_artifacts_or_baseline(self):
        self.meta["model"] = '<script>alert("test")</script>'
        card = report.build_scorecard(self.root / "nothing", None, self.meta, 2)
        self.assertEqual(card["conclusions"]["counts"]["blocked"], 9)
        html = report.render_html(card)
        self.assertNotIn('<script>alert(', html)
        self.assertNotIn('class="column current"', html)
        self.assertIn("9 项待补评", report.render_markdown(card))
