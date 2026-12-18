import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
            "samples": 100, "errors": 1, "controlled_runs": 101, "controlled_graded": 100,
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
                                 "scored_tasks": 2, "avg_reward": .67, "pass_hat_ks": {"1": .731},
                                 "infra_error_count": 1, "coverage_ok": True})
        self.gaia()

    def write(self, stem, data):
        path = self.root / stem / ("gaia/report.json" if stem == "gaia" else "summary.json")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def read(self, stem):
        return json.loads((self.root / stem / "summary.json").read_text())

    def full_skillcraft(self):
        data = self.read("skillcraft-final")
        data.update(expected_tasks=126, baseline_tasks=126, evolution_tasks=126,
                    baseline_pass_rate=100 / 126, evolution_pass_rate=100 / 126)
        for arm, _ in report.SKILLCRAFT_ARMS:
            rows = data["case_outcomes"]["skillcraft." + arm + "_pass"]
            rows[-1][-1] = False
            rows.extend([[str(i), "s", False] for i in range(123)])
            data["arm_counts"][arm].update(graded_tasks=126, ungraded_tasks=0)
            data["token_usage"][arm]["observed"] = 126
        self.write("skillcraft-final", data)
        return data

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

    def skills_card(self, passed, previous=None):
        data = self.read("go-benchmarks-report")
        data["benchmarks"]["anthropic_skills"]["agent_suite"] = "passed" if passed else "failed"
        data["case_outcomes"]["anthropic_skills.agent_suite"] = [
            ["task%d" % i, "composed", passed] for i in range(8)]
        self.write("go-benchmarks-report", data)
        return self.card(previous)

    def test_coverage_and_real_zero(self):
        card = self.card()
        benches = report.bench_lookup(card)
        self.assertEqual(card["conclusions"]["counts"], dict(complete=5, execution_error=2, blocked=2, missing=0))
        self.assertEqual(benches["summary-lme"]["coverage_counts"], dict(ran=6, graded=5, planned=6))
        lme = benches["summary-lme"]["overview"]
        self.assertEqual((lme["display"], lme["is_reference"], lme["graded"], lme["planned"]), ("100%", True, 1, 2))
        self.assertIsNone(benches["knowledge-zh"]["overview"]["value"])
        self.assertEqual(benches["memory-locomo"]["overview"]["display"], "0.000")
        self.assertEqual(benches["gaia"]["overview"]["display"], "0%")
        self.assertEqual(benches["tau-retail"]["overview"]["display"], "73.10%")
        self.assertEqual(benches["tau-retail"]["execution_errors"], 1)
        self.assertEqual(benches["tau-retail"]["missing_judgments"], 0)
        self.assertEqual(benches["summary-lme"]["missing_judgments"], 1)
        self.assertEqual(benches["summary-lme"]["execution_errors"], 0)
        self.assertEqual(benches["anthropic_skills"]["overview"]["display"], "0%")
        self.assertEqual(benches["gaia"]["issues"], ["超时 1 题"])
        for out in (report.render_html(card), report.render_markdown(card)):
            self.assertNotIn("整体稳定", out)
            self.assertIn("73.10%（参考 3/4）", out)
            self.assertIn("100%（参考 1/2）", out)
            self.assertIn("85.00% · 85 / 100", out)
            self.assertNotIn("暂不出分", out)
            for text in ("5 项评分完整", "2 项执行异常", "2 项待补评", "100 / 800", "1 题超时", "裁判空答"):
                self.assertIn(text, out)
        rendered = report.render_html(card)
        self.assertNotIn('class="column prior"', rendered)
        self.assertEqual(rendered.count('class="column current"'), 8)
        self.assertEqual(rendered.count('class="bar-action reference"'), 3)

    def test_group_effects_exclude_missing_labels(self):
        benches = report.bench_lookup(self.card())
        self.assertEqual(benches["activationbench"]["token_change_percent"], -75)
        skill = benches["skillcraft"]
        self.assertNotIn("token_change_percent", skill)
        self.assertNotIn("quality_change", skill)
        self.assertEqual(skill["paired"], 2)
        self.assertEqual(skill["overview"]["display"], "33.33%")
        self.assertEqual(skill["reference_scores"]["skillcraft.baseline_pass"]["value"], 50)
        self.assertNotIn("skillcraft.pairs", report.analysis_evidence(self.card()))
        self.assertEqual(skill["pairs"]["gained"], [("b", "s2")])
        self.assertEqual(skill["pairs"]["lost"], [("a", "s1")])
        self.assertEqual(skill["pairs"]["ungraded"], [("c", "")])

    def test_analysis_uses_aggregate_evidence_and_matched_tasks_only(self):
        self.full_skillcraft()
        card = self.card()
        sk = report.bench_lookup(card)["skillcraft"]
        sk["case_diagnostics"] = {"evolution": [
            {"task": "a", "variant": "s1", "execution_issue": "tool_iteration_limit"},
            {"task": "a", "variant": "s2", "execution_issue": "tool_iteration_limit"},
            {"task": "c", "variant": "", "execution_issue": "timeout"}]}
        sk["failure_details"]["skillcraft.evolution_pass"] = [{"reason": "raw private log"}]
        data = report.analysis_input(card)
        facts = report.analysis_evidence(card)
        complete = {b["id"] for b in card["benchmarks"] if b["scoring_status"] == "complete"}
        self.assertEqual({key.split(".")[0] for key in facts}, complete)
        self.assertEqual(data["benefit_sources"], [])
        self.assertEqual((sk["token_change_percent"], sk["quality_change"], sk["paired"]), (10, -1, 126))
        self.assertEqual(data["regression_sources"], [])
        self.assertIn("新增通过 1 道，新增失败 1 道", facts["skillcraft.pairs"])
        self.assertIn("1/1", facts["skillcraft.lost.tool_iteration_limit"])
        self.assertNotIn("skillcraft.lost.timeout", facts)
        self.assertNotIn("raw private log", json.dumps(facts))
        self.assertNotIn("gaia.history", facts)
        self.assertNotIn("summary-lme.modes", facts)
        self.assertIn("gaia.history", report.analysis_evidence(self.card(card)))

    def test_no_request_or_focus_without_a_significant_change(self):
        base = self.skills_card(False)
        for card in (base, self.skills_card(False, base)):
            with patch.object(report, "request_analysis") as ask:
                report.add_analysis(card)
            ask.assert_not_called()
            self.assertNotIn("analysis_error", card["conclusions"])
            for text in (report.render_html(card), report.render_markdown(card)):
                for label in ("排查方向", "优先处理", "重点关注", "AI 分析", "可能受益模块"):
                    self.assertNotIn(label, text)

    def test_improvement_uses_gain_examples_and_benefited_modules(self):
        base = self.skills_card(False)
        card = self.skills_card(True, base)
        self.assertEqual(card["conclusions"]["improvements"], ["anthropic_skills.agent_pass_rate"])
        series = "anthropic_skills.agent_suite"
        logs = {series: {"task%d · composed" % i: {"answer": "new"} for i in range(8)}}
        key = "anthropic_skills.history"
        pairs = {key: report.paired_examples(card, base, logs, {}, "anthropic_skills"),
                 "gaia.history": {"unrelated": {"change": "loss"}}}
        self.assertEqual(len(pairs[key]), 8)
        pairs[key]["reverse"] = {"series": series, "change": "loss", "current": {"answer": "reverse"}}
        data = report.analysis_input(card, pairs)
        self.assertEqual(data["benefit_sources"], [key])
        self.assertEqual(data["regression_sources"], [])
        self.assertEqual(list(data["samples"]), [key])
        self.assertEqual(list(data["evidence"]), [key])
        detail = {"why": "提交的文件通过了验收。", "verify": "核对同题执行记录。", "modules": ["技能执行"],
                  "examples": {"task0 · composed": "该组合题本次通过验收。", "reverse": "仍有未通过的题目。"}}
        benefit = {"title": "组合题通过率提升", "analysis": "组合题通过率提升，更多产物通过验收。", "evidence": [key], "detail": detail}
        response = {"benefits": [benefit], "concerns": [], "actions": []}
        for bad in ({"examples": {"reverse": "只有反向对照。"}}, {"modules": ["记忆检索"]}):
            with self.assertRaises(ValueError):
                report.validate_analysis(dict(response, benefits=[dict(benefit, detail=dict(detail, **bad))]), data)
        with patch.object(report, "request_analysis", return_value=(response, {})) as ask:
            report.add_analysis(card, pairs)
        ask.assert_called_once_with("test", data)
        for render in (report.render_html, report.render_markdown):
            text = render(card)
            self.assertNotIn("组合题通过率提升，更多产物", text)
            for label in ("重点关注", "可能受益模块", "tool/skill", "收益分析", "得分样本", "反向对照", "通过了验收"):
                self.assertIn(label, text)
            for label in ("指标解读", "排查方向", "失分分析", "失分样本", "优先处理", "P0 ", "任务用量下降"):
                self.assertNotIn(label, text)
        self.assertNotIn('class="priority P0"', report.render_html(card))

    def test_gain_prompt_flags_missing_prior_summary(self):
        key = "summary-lme.history"
        data = dict(focus=[key], evidence={key: "新增答对"}, regression_sources=[], benefit_sources=[key],
                    samples={key: {"q": {"change": "gain", "previous": {"answer": "unknown"}}}})
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
        with patch.dict("os.environ", OPENAI_BASE_URL="https://example.invalid", OPENAI_API_KEY="test"), \
                patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as send:
            report.request_analysis("test", data)
        prompt = json.loads(send.call_args[0][0].data)["messages"][0]["content"]
        self.assertIn("缺少完整的基线摘要记录", prompt)
        self.assertIn("benefits 1 条，concerns 和 actions 各 0 条", prompt)
        self.assertIn("benefits[0] 内填写 detail，至少举一个 gain", prompt)

    def test_mixed_changes_cover_all_significant_benchmarks_once(self):
        def build(improved, previous=None):
            gaia = [["task%d" % i, "1", not improved] for i in range(8)]
            self.write("gaia", {"total": 8, "scorer": "official", "accuracy": 0 if improved else 100,
                                "passed": 0 if improved else 8, "graded_cases": 8, "timed_out": 0,
                                "case_outcomes": {"gaia.accuracy": gaia}})
            go = self.read("go-benchmarks-report")
            go["benchmarks"]["activationbench"].update(tasks=8, dynamic_pass_rate=int(not improved))
            go["case_outcomes"]["activationbench.dynamic"] = gaia
            go["case_outcomes"]["activationbench.static"] = [["task%d" % i, "1", True] for i in range(8)]
            self.write("go-benchmarks-report", go)
            return self.skills_card(improved, previous)
        card = build(True, build(False))
        data = report.analysis_input(card)
        self.assertEqual(set(data["regression_sources"]), {"activationbench.history", "gaia.history"})
        self.assertEqual(data["benefit_sources"], ["anthropic_skills.history"])
        self.assertEqual(set(data["focus"]), set(data["evidence"]))
        def row(k):
            return {"title": "任务验收", "analysis": "核对产物。", "evidence": [k]}

        answer = {"benefits": [row(k) for k in data["benefit_sources"]],
                  "concerns": [row(k) for k in data["regression_sources"]],
                  "actions": [dict(row(k), priority="P0") for k in data["regression_sources"]]}
        for wrong in ([], [row("gaia.history")], [row("toolsearch.history")]):
            with self.assertRaises(ValueError):
                report.validate_analysis(dict(answer, benefits=wrong), data)
        with patch.object(report, "request_analysis", return_value=(answer, {})) as ask:
            report.add_analysis(card)
        ask.assert_called_once_with("test", data)
        html = report.render_html(card)
        self.assertEqual(html.count('class="focus-item"'), 3)
        self.assertEqual(html.count('class="priority P0"'), 2)
        self.assertEqual(html.count('class="priority gain"'), 1)
        self.assertEqual(html.count('class="ai-body"'), 3)
        self.assertIn("AI 收益与失分分析", html)
        self.assertEqual(set(report.DECLINE_EXPLANATIONS), set(report.CORE))
        for text in (html, report.render_markdown(card)):
            self.assertEqual(text.count("指标解读"), 2)
            for bid in ("activationbench", "gaia"):
                self.assertEqual(text.count(report.DECLINE_EXPLANATIONS[bid]), 1)
            self.assertNotIn(report.DECLINE_EXPLANATIONS["anthropic_skills"], text)

    def test_single_analysis_request_and_clickable_evidence(self):
        card = self.skills_card(False, self.skills_card(True))
        items = {"benefits": [],
                 "concerns": [{"title": "组合任务未通过", "analysis": "本批组合题均未通过。",
                               "evidence": ["anthropic_skills.history"]}],
                 "actions": [{"priority": "P0", "title": "复查组合任务", "analysis": "核对技能调用记录。",
                              "evidence": ["anthropic_skills.history"]}]}
        result = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(items)}}],
                  "usage": {"total_tokens": 91}}
        with patch.dict("os.environ", OPENAI_BASE_URL="https://example.invalid/v1/", OPENAI_API_KEY="test-secret"), \
                patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(result).encode())) as send:
            report.add_analysis(card)
        send.assert_called_once()
        req = send.call_args[0][0]
        self.assertEqual(req.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(json.loads(req.data)["model"], "test")
        self.assertIn('actions[0].evidence 必须完整填写 ["anthropic_skills.history"]',
                      json.loads(req.data)["messages"][0]["content"])
        self.assertIn("候选排查模块为技能加载、技能执行", json.loads(req.data)["messages"][0]["content"])
        self.assertEqual(json.loads(json.loads(req.data)["messages"][1]["content"])["focus"], ["anthropic_skills.history"])
        self.assertNotIn(b"test-secret", req.data)
        self.assertNotIn("test-secret", json.dumps(card))
        html = report.render_html(card)
        visible = html.split('id="conclusions"', 1)[1].split('<details', 1)[0]
        for text in ("组合任务未通过", "技能加载 <code>SkillsRequestProcessor</code>", "技能执行 <code>tool/skill</code>", "核对技能调用记录"):
            self.assertIn(text, visible)
        self.assertNotIn("ContentRequestProcessor", visible)
        self.assertNotIn("优先处理", visible)
        for text in (re.sub(r"<[^>]+>", "", html), report.render_markdown(card)):
            for value in ("AI 分析 · test · 91 Token", "排查方向", "重点关注", "核对技能调用记录。"):
                self.assertIn(value, text)
        self.assertIn('href="#row-activationbench"', html)
        self.assertIn('href="#row-anthropic_skills"', html)
        self.assertIn('href="#row-anthropic_skills">查看明细', html)
        for text, end in ((html, 'id="chart"'), (report.render_markdown(card), "## 评测明细")):
            intro, details = text.split("报告结论", 1)[1].split(end, 1)
            self.assertNotIn("动态激活", intro)
            self.assertNotIn("activationbench", json.dumps(card["conclusions"]["analysis"]))
            for value in ("91 Token", "失分样例"):
                self.assertNotIn(value, intro)
                self.assertIn(value, details)
            self.assertIn("ActivationBench", details)

    def test_loss_samples_come_from_the_same_task_and_verified_build(self):
        series = "anthropic_skills.agent_suite"
        base = self.skills_card(True)
        card = self.skills_card(False, base)
        folder = self.root / "previous"
        folder.mkdir()
        prev = folder / "scorecard.json"
        case_id = "task0 · composed"
        prior_log = {series: {case_id: {"answer": "previous"}}}
        current_log = {series: {case_id: {"answer": "current"}, "unknown": {"answer": "secret"}}}
        for number in ["1", "9"]:
            (folder / "case-evidence.json").write_text(json.dumps({"build_num": number, "cases": prior_log}))
            with patch.object(report, "collect_case_logs", return_value=current_log):
                pairs = report.prepare_case_evidence(self.root, self.root, card, base, prev, ["anthropic_skills"])
            data = report.analysis_input(card, pairs)
            examples = data["samples"]["anthropic_skills.history"]
            self.assertEqual(set(examples), {case_id})
            self.assertNotIn("secret", json.dumps(data))
            self.assertEqual("previous" in examples[case_id], number == "1")
            self.assertEqual(examples[case_id]["change"], "loss")
            if number == "1":
                self.assertEqual(examples[case_id]["previous"]["answer"], "previous")
        self.assertEqual(json.loads((self.root / "case-evidence.json").read_text())["build_num"], "2")

    def test_case_analysis_checks_citations_and_places_actions_under_focus(self):
        base = self.skills_card(True)
        card = self.skills_card(False, base)
        key = "anthropic_skills.history"
        pairs = {key: {"task0": {"series": "anthropic_skills.agent_suite", "change": "loss", "current": {"answer": "<script>example</script>"}},
                       "task1": {"change": "gain", "current": {"answer": "other"}}}}
        data = report.analysis_input(card, pairs)
        detail = {"why": "验收缺少文件。", "verify": "检查工作目录。", "modules": ["技能执行"],
                  "examples": {"task0": "本次验收未通过。"}}
        action = {"title": "核查输出", "analysis": "检查写入结果。", "priority": "P0",
                  "evidence": [key], "detail": detail}
        response = {"benefits": [], "concerns": [
            {"title": "文件未通过验收", "analysis": "加载记录存在。", "evidence": [key]}], "actions": [action]}
        for invalid in [{"modules": ["虚构模块"]}, {"examples": {"unknown": "伪造题号"}},
                        {"examples": {"task1": "只有反向样本"}}]:
            with self.assertRaises(ValueError):
                report.validate_analysis(dict(response, actions=[dict(action, detail=dict(detail, **invalid))]), data)
        with patch.object(report, "request_analysis", return_value=(response, {})) as send:
            report.add_analysis(card, pairs)
        send.assert_called_once()
        page = report.render_html(card)
        self.assertIn('id="ai-analysis"', page)
        self.assertIn("查看记录", page)
        self.assertIn("&lt;script&gt;example", page)
        self.assertNotIn("<script>example", page)
        self.assertNotIn("优先处理", page)
        self.assertNotIn("手动复盘", page.split('id="conclusions"')[1].split('id="chart"')[0])
        self.assertIn("检查工作目录。", report.render_markdown(card))
        self.assertNotIn("task1", card["conclusions"]["analysis"]["records"][key])

    def test_fluctuations_do_not_trigger_analysis_even_with_paired_logs(self):
        self.gaia(passed=True)
        base = self.card()
        self.gaia(passed=False)
        card = self.card(base)
        self.assertEqual(report.bench_lookup(card)["gaia"]["change"]["status"], "uncertain")
        key = "gaia.history"
        pairs = {key: {"same": {"change": "loss", "current": {"answer": "pending"}}}}
        with patch.object(report, "request_analysis") as send:
            report.add_analysis(card, pairs)
            send.assert_not_called()
        data = report.analysis_input(card, pairs)
        self.assertEqual(data["focus"], [])
        self.assertEqual(data["evidence"], {})
        self.assertEqual(data["samples"], {})
        for text in (report.render_html(card), report.render_markdown(card)):
            self.assertIn("疑似波动", text)
            self.assertIn("主分持平", text)
            self.assertNotIn("重点关注", text)
            self.assertNotIn("AI 分析", text)
        self.assertEqual(data["regression_sources"], [])
        self.assertEqual(card["conclusions"]["regressions"], [])

    def test_activation_log_distinguishes_unknown_framework_results_and_tool_visibility(self):
        c = {"task_id": "calendar", "mode": "dynamic-activation", "required_tools": ["calendar_list"],
             "requests": [{"visible_tools": ["skill_load"]}, {"visible_tools": ["calendar-tools_calendar_list"]}],
             "tool_calls": [{"name": "skill_load", "framework": True, "succeeded": False},
                            {"name": "calendar-tools_calendar_list", "succeeded": False, "outcome_known": True}]}
        _, _, row = next(report.log_records("go-benchmarks-report", "activationbench/report.json", {"results": [c]}))
        self.assertEqual(row["visible_required"], [[], ["calendar_list"]])
        self.assertIsNone(json.loads(row["calls"])[0]["succeeded"])
        self.assertIs(json.loads(row["calls"])[1]["succeeded"], False)

    def test_qualified_summary_and_model_input_evidence(self):
        data = [{"question_id": "x", "question": "Where?", "answer": "Name",
                 "summary": {"summary_text": "Name", "answer_input": [{"content": "context Name"}],
                             "answer": "Name", "correct": False, "answer_finish_reason": "stop"},
                 "long_context": {"answer": "Name.", "correct": True},
                 "summary_ondemand": {"answer": "Name", "correct": True}}]
        _, cid, row = next(report.log_records("summary-lme-final", "cases.json", data))
        self.assertEqual(cid, "x")
        self.assertTrue(row["summary_in_input"])
        self.assertTrue(row["same_answer_different_verdict"])
        self.assertEqual(row["search_calls"], 0)
        self.assertEqual(row["finish"], "stop")
        self.assertNotIn("search_excerpt", row)
        self.assertNotIn("private", report.excerpt("Authorization: Bearer private"))
        self.assertNotIn("test@example.com", report.excerpt("test@example.com"))
        self.assertIn("Name", report.excerpt("a" * 200 + "Name", 32, "Name"))


    def test_analysis_rejects_unsupported_claims(self):
        data = report.analysis_input(self.skills_card(True, self.skills_card(False)))
        for text in ("缺判任务已有回答可重判", "网关出现限流", "多通过 9 题", "<script>", "明显提升"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                row = {"title": "分析", "analysis": text, "evidence": ["anthropic_skills.history"]}
                report.validate_analysis(dict(benefits=[row], concerns=[], actions=[]), data)

    def test_analysis_failure_keeps_labeled_rule_report_without_retry(self):
        for error in (TimeoutError(), ValueError("bad response")):
            card = self.skills_card(False, self.skills_card(True))
            original = card["conclusions"]["findings"]
            with patch.object(report, "request_analysis", side_effect=error) as ask, patch("sys.stderr", io.StringIO()):
                report.add_analysis(card)
            ask.assert_called_once()
            self.assertEqual(card["conclusions"]["findings"], original)
            for text in (report.render_html(card), report.render_markdown(card)):
                self.assertIn("规则总结", text)
                self.assertIn("Anthropic Skills 可能涉及技能加载", text)

    def test_history_includes_partial_scores_and_keeps_identity_checks(self):
        self.lme(True)
        first = self.card()
        self.gaia(passed=True)
        card = self.card(first)
        self.assertEqual(card["conclusions"]["comparable"], 7)
        self.assertEqual(card["conclusions"]["improvements"], [])
        self.assertIn("1 项疑似波动", card["conclusions"]["verdict"])
        self.assertIn("基线 #1", report.render_markdown(card))
        self.assertEqual(report.render_html(card).count('class="column prior"'), 7)
        self.gaia("different", True)
        self.lme(True, 10)
        first["benchmarks"][4]["sample_ids"] = ["other"]
        card = self.card(first)
        for key in ("summary-lme", "memory-locomo", "gaia"):
            self.assertIsNone(report.bench_lookup(card)[key]["overview"]["previous"])
        self.assertNotIn("gaia.accuracy", card["case_comparison"]["groups"])

    def test_history_prioritizes_performance_moves_and_matched_outcomes(self):
        self.gaia(passed=True)
        first = self.card()
        self.gaia(passed=False)
        data = self.read("go-benchmarks-report")
        data["case_outcomes"]["anthropic_skills.agent_suite"][0][2] = True
        self.write("go-benchmarks-report", data)
        card = self.card(first)
        c = card["conclusions"]
        self.assertIn("0 项明显提升、0 项明显下降、2 项疑似波动、5 项主分持平", c["verdict"])
        ai = report.analysis_input(card)
        self.assertNotIn("anthropic_skills.history", ai["benefit_sources"])
        self.assertEqual(ai["regression_sources"], [])
        self.assertFalse(ai["evidence"])
        facts = report.analysis_evidence(card)
        self.assertIn("新增通过 0 次，新增失败 1 次", facts["gaia.history"])
        self.assertIn("新增通过 1 次，新增失败 0 次", facts["anthropic_skills.history"])
        self.assertIn("汇总对比", facts["summary-lme.history"])
        self.assertEqual(report.bench_lookup(card)["gaia"]["change"]["p_value"], 1)
        with self.assertRaises(ValueError):
            report.validate_analysis({"benefits": [], "concerns": [],
                "actions": [{"priority": "P0", "title": "核对失败用例", "analysis": "比对本轮和基线的最终回答。",
                             "evidence": ["gaia.history"]}]}, ai)

    def test_exact_paired_test_and_repeated_conversation(self):
        self.assertAlmostEqual(report.paired_p_value([1] * 9 + [-1] * 12), .6636238098144531)
        self.assertEqual(report.paired_p_value([-1] * 6), .03125)
        self.assertEqual(report.paired_p_value([0, 1, -1]), 1)
        d = self.read("memory-final")
        ids = ["s/q%d" % i for i in range(10)]
        d.update(questions=10, expected_questions=10, graded_questions=10, sample_ids=ids,
                 qa_scores=dict.fromkeys(ids, 1), official_score=1)
        self.write("memory-final", d)
        base = self.card()
        d.update(qa_scores=dict.fromkeys(ids, 0), official_score=0)
        self.write("memory-final", d)
        b = report.bench_lookup(self.card(base))["memory-locomo"]
        self.assertEqual((b["change"]["status"], b["change"]["p_value"]), ("uncertain", 1))
        del report.bench_lookup(base)["memory-locomo"]["qa_scores"]
        old = report.bench_lookup(self.card(base))["memory-locomo"]
        self.assertIn("缺少完整配对记录", old["change"]["reason"])
        self.assertEqual(old["overview"]["delta"], -1)

    def test_skill_variants_share_one_task_and_small_changes_need_review(self):
        metric = "skillcraft.evolution_pass"
        group = dict(matched=300, new_pass=[("skill/" + v, "") for v in ("e1", "e2", "e3", "m1", "m2", "h1")])
        card = dict(threshold=2, case_comparison={"groups": {metric: group}})
        b = dict(id="skillcraft", primary_metric=metric, overview=dict(scale=100, delta=2))
        grouped = report.primary_change(card, b, {})
        self.assertEqual((grouped["status"], grouped["p_value"]), ("uncertain", 1))
        group["new_pass"] = [("skill%d/e1" % i, "") for i in range(6)]
        self.assertEqual(report.primary_change(card, b, {})["status"], "up")
        group["matched"] = 600
        b["overview"]["delta"] = 1
        self.assertEqual(report.primary_change(card, b, {})["status"], "uncertain")

    def test_summary_regression_needs_consistent_prompt_and_trace_evidence(self):
        self.lme(True)
        data = self.read("summary-lme-final")
        ids = ["q%d" % i for i in range(8)]
        data.update(cases=8, expected_cases=8, answers=24, paired=8, sample_ids=ids,
                    qa_scores=dict.fromkeys(ids, 1), answer_instruction="private instruction",
                    mode_traces={k: dict(long_context=True, summary_ondemand=True, calls=1) for k in ids})
        for mode in report.LME_MODE:
            data[mode].update(accuracy=1, correct_count=8, graded_count=8)
        self.write("summary-lme-final", data)
        base = self.card()
        data["summary"].update(accuracy=0, correct_count=0)
        data["qa_scores"] = dict.fromkeys(ids, 0)
        data["mode_traces"]["q1"]["calls"] = 0
        self.write("summary-lme-final", data)
        lost = self.card(base)
        self.assertEqual(lost["conclusions"]["regressions"], ["summary-lme.accuracy_summary"])
        ai = report.analysis_input(lost)
        self.assertNotIn("summary-lme.modes", ai["benefit_sources"])
        self.assertEqual(list(report.action_evidence(ai)), [["summary-lme.history", "summary-lme.trace"]])
        self.assertIn("其中 7 道实际调用了检索", ai["evidence"]["summary-lme.trace"])
        self.assertNotIn("private instruction", json.dumps(ai))
        explanation = report.DECLINE_EXPLANATIONS["summary-lme"]
        for render in (report.render_html, report.render_markdown):
            text = render(lost)
            self.assertIn(explanation, text)
            self.assertIn("可能涉及会话摘要生成（session/summary）或上下文组装（ContentRequestProcessor）", text)
        action = dict(priority="P0", title="复核会话摘要", analysis="核对摘要与原始证据。",
                      evidence=["summary-lme.history", "summary-lme.trace"])
        observation = dict(title="复核会话摘要", analysis="新增错题在完整对话下均答对。", evidence=["summary-lme.history"])
        answer = dict(benefits=[], concerns=[observation], actions=[action])
        report.validate_analysis(answer, ai)
        with self.assertRaises(ValueError):
            report.validate_analysis(dict(answer, actions=[dict(action, evidence=["summary-lme.history"])]), ai)
        with patch.object(report, "request_analysis", return_value=(answer, {})):
            report.add_analysis(lost)
        for rendered, end in [(report.render_html(lost), 'id="chart"'), (report.render_markdown(lost), "## 评测明细")]:
            intro, details = rendered.split("报告结论", 1)[1].split(end, 1)
            for text in ("复核会话摘要", "明显下降", "P0"):
                self.assertIn(text, intro)
            self.assertLess(intro.index("重点关注"), intro.index("指标解读"))
            self.assertLess(intro.index(explanation), intro.index(observation["analysis"]))
            self.assertNotIn(explanation, details)
            for text in ("其中 7 道实际调用了检索", "失分样例", "配对检验", "-100.00 个百分点"):
                self.assertNotIn(text, intro)
                self.assertIn(text, details)
            self.assertNotIn("%", intro)
        self.assertNotIn("实际调用", "".join(lost["conclusions"]["lines"]))
        with self.assertRaises(ValueError):
            report.validate_analysis(dict(answer, actions=[dict(action, priority="P1")]), ai)
        data["answer_instruction"] = "changed"
        self.write("summary-lme-final", data)
        changed = self.card(base)
        self.assertEqual(changed["conclusions"]["regressions"], [])
        self.assertIn("提示词有变", report.bench_lookup(changed)["summary-lme"]["change"]["reason"])
        with patch.object(report, "request_analysis") as ask:
            report.add_analysis(changed)
        ask.assert_not_called()
        for text in (report.render_html(changed), report.render_markdown(changed)):
            self.assertIn("未发现明显的框架性能回退", text)
            self.assertIn("提示词有变", text)
            for label in ("优先处理", "排查方向", "重点关注", "指标解读", "AI 分析"):
                self.assertNotIn(label, text)
        ai = report.analysis_input(changed)
        self.assertEqual(ai["focus"], [])
        with self.assertRaises(ValueError):
            report.validate_analysis(dict(answer, actions=[dict(action, priority="P1",
                                     evidence=["summary-lme.history"])]), ai)
        with self.assertRaises(ValueError):
            report.validate_analysis(dict(answer, actions=[dict(action, priority="P1", title="明显下降")]), ai)

    def test_token_history_compares_the_same_mode_only_when_scores_are_comparable(self):
        first = self.card()
        data = self.read("go-benchmarks-report")
        data["benchmarks"]["activationbench"]["dynamic_tokens"] = 75
        self.write("go-benchmarks-report", data)
        card = self.card(first)
        ai = report.analysis_input(card)
        self.assertFalse(ai["benefit_sources"])
        self.assertFalse(ai["evidence"])
        facts = report.analysis_evidence(card)
        self.assertIn("动态激活总 Token -25.00%", facts["activationbench.history"])
        self.assertIn("Token -81.25%", facts["activationbench.compare"])
        for rendered, end in [(report.render_html(card), 'id="chart"'), (report.render_markdown(card), "## 评测明细")]:
            intro, details = rendered.split("报告结论", 1)[1].split(end, 1)
            self.assertNotIn("%", intro)
            self.assertIn("较基线 -25.00%", details)
        self.meta["model"] = "other"
        other = self.card(first)
        self.assertNotIn("activationbench.history", report.analysis_evidence(other))
        self.assertNotIn("用量较基线减少", "".join(other["conclusions"]["lines"]))

    def test_no_baseline_uses_within_run_contrasts_not_infrastructure(self):
        self.lme(True)
        lme = self.read("summary-lme-final")
        lme["summary_ondemand"].update(accuracy=1, correct_count=2)
        self.write("summary-lme-final", lme)
        card = self.card()
        card["baseline"] = dict(mode="specified", requested_build="12", candidate_build=None, reason="未取得评分卡。")
        card["conclusions"] = report.core_conclusions(card)
        for text, end in [(report.render_html(card), 'id="chart"'), (report.render_markdown(card), "| Benchmark")]:
            intro = text.split("报告结论", 1)[1].split(end, 1)[0]
            self.assertIn("与静态挂载相比，动态激活的任务通过率", intro)
            self.assertIn("启用原文回查", intro)
            self.assertNotIn("%", intro)
            self.assertIn("组合题", intro)
            for issue in ("执行失败", "评分日志", "未取得评分卡", "补判", "补跑"):
                self.assertNotIn(issue, intro)
            self.assertIn("未取得评分卡", text)
        self.assertEqual(report.analysis_input(card)["focus"], [])

    def test_composed_acceptance_is_distinct_from_skill_evidence(self):
        path = self.root / "go-benchmarks-report/summary.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["case_outcomes"]["anthropic_skills.agent_suite"] = [
            ["docx", "doc", False], ["page", "composed", False], ["deck", "composed", False]]
        self.write("go-benchmarks-report", data)
        old = self.card()
        data["case_outcomes"]["anthropic_skills.agent_suite"][1][2] = True
        data["benchmarks"]["anthropic_skills"].update(scorer="anthropic-skills-artifact-v1", composed_cases=[
            {"name": "page", "artifact_passed": True, "expected_skills": ["brand", "frontend"],
             "loaded_skills": ["brand", "frontend", "brand"], "matched_execution_skills": ["brand"]},
            {"name": "deck", "artifact_passed": False, "expected_skills": ["brand", "gif", "slides"],
             "loaded_skills": ["brand", "gif"], "matched_execution_skills": ["brand", "gif", "slides"]}])
        data["benchmarks"]["anthropic_skills"]["agent_case_failures"] = [
            {"name": "deck", "group": "composed", "failure_type": "assertion_failure", "reason": "no output files produced"}]
        self.write("go-benchmarks-report", data)
        card = self.card(old)
        metrics = report.metric_lookup(card)
        main = metrics["anthropic_skills.agent_pass_rate"]
        self.assertAlmostEqual(main["value"], 100 / 3)
        self.assertEqual(main["comparison_reason"], "指标口径不同")
        self.assertIsNone(main["delta"])
        self.assertNotIn("anthropic_skills.agent_suite", card["case_comparison"]["groups"])
        for key in ("skill_load_coverage", "skill_execution_match"):
            score = metrics["anthropic_skills." + key]
            self.assertEqual((score["passed"], score["n"], score["value"], score["headline"]), (4, 5, 80, False))
        facts = report.analysis_evidence(card)
        self.assertNotIn("anthropic_skills.history", facts)
        self.assertNotIn("anthropic_skills.missing", facts)
        self.assertIn("产物通过但命令未全部匹配的任务有 1 道", facts["anthropic_skills.skills"])
        self.assertIn("组合题产物验收 1/2", facts["anthropic_skills.groups"])
        self.assertIn("1 道未生成产物", facts["anthropic_skills.artifacts"])
        self.assertNotIn("frontend", json.dumps(facts))
        for view in (report.render_html(card), report.render_markdown(card)):
            for text in ("组合题产物验收", "技能加载覆盖率", "技能执行匹配率", "未匹配到成功命令", "frontend"):
                self.assertIn(text, view)
        same = self.card(card)
        self.assertEqual(report.metric_lookup(same)["anthropic_skills.agent_pass_rate"]["delta"], 0)
        self.assertIn("anthropic_skills.history", report.analysis_evidence(same))

    def test_toolsearch_control_does_not_move_search_score_or_history(self):
        first = self.card()
        source = self.read("go-benchmarks-report")
        source["case_outcomes"]["toolsearch.mode_none"][0][-1] = False
        source["benchmarks"]["toolsearch"]["modes"]["none"].update(passed=0, score=0)
        self.write("go-benchmarks-report", source)
        card = self.card(first)
        metrics = report.metric_lookup(card)
        score = metrics["toolsearch.search_sessions"]
        self.assertEqual((score["n"], score["passed"], score["delta"]), (3, 3, 0))
        self.assertEqual(metrics["toolsearch.mode_none"]["value"], 0)
        self.assertIn("搜索分差 +100.00 个百分点", report.render_markdown(card))
        self.assertIn("配对 3 次，新增通过 0 次，新增失败 0 次", report.analysis_evidence(card)["toolsearch.history"])
        source["case_outcomes"]["toolsearch.mode_none"][0][0] = "other"
        self.write("go-benchmarks-report", source)
        self.assertNotIn("搜索分差", report.render_markdown(self.card(first)))
        del source["case_outcomes"]["toolsearch.mode_none"]
        del source["benchmarks"]["toolsearch"]["modes"]["none"]
        self.write("go-benchmarks-report", source)
        self.assertEqual(report.bench_lookup(self.card(first))["toolsearch"]["overview"]["delta"], 0)

    def test_control_only_cannot_supply_a_search_score(self):
        data = self.read("go-benchmarks-report")
        for mode in report.SEARCH_MODES:
            del data["case_outcomes"]["toolsearch.mode_" + mode]
            del data["benchmarks"]["toolsearch"]["modes"][mode]
        self.write("go-benchmarks-report", data)
        search = report.bench_lookup(self.card())["toolsearch"]
        self.assertIsNone(search["overview"]["value"])
        self.assertEqual(search["reference_scores"]["toolsearch.mode_none"]["value"], 100)

    def test_rgb_primary_uses_retrieved_answer_hits_independently_of_ragas_and_control(self):
        data = self.read("knowledge-zh-final")
        rows = [["rgb_zh_%s" % i, "", i < 469] for i in range(500)]
        data.update(samples=500, errors=0, retrieval_graded=485, sample_ids=["noise/1"],
                    case_outcomes={"knowledge-zh.answer_hit": rows},
                    metrics={"answer_correctness": .413, "faithfulness": .91},
                    metric_shards={"answer_correctness": {"s1": 250, "s2": 250}, "faithfulness": {"s1": 250, "s2": 235}})
        self.write("knowledge-zh-final", data)
        first = self.card()
        rgb = report.bench_lookup(first)["knowledge-zh"]
        self.assertEqual((rgb["scoring_status"], rgb["overview"]["display"]), ("complete", "93.80%"))
        self.assertEqual(rgb["coverage_counts"], dict(ran=500, graded=500, planned=500))
        self.assertEqual(rgb["retrieval_graded"], 485)
        self.assertIn("命中 469/500", report.analysis_evidence(first)["knowledge-zh"])
        self.assertIn("0.413", report.analysis_evidence(first)["knowledge-zh.retrieval"])
        for text in (report.render_html(first), report.render_markdown(first)):
            self.assertIn("端到端答案命中率 93.80%", text)
            self.assertIn("命中 469 / 500", text)
            self.assertIn("受控问答 · 已判 100 / 800", text)
            self.assertNotIn("41.30%", text)
        data.update(sample_ids=["noise/2"], controlled_graded=800, controlled_runs=800, controlled_failures=[])
        data["metrics"] = {}
        rows[0][2] = False
        self.write("knowledge-zh-final", data)
        cur = self.card(first)
        self.assertAlmostEqual(report.bench_lookup(cur)["knowledge-zh"]["overview"]["delta"], -.2)
        self.assertIn("配对 500 次，新增通过 0 次，新增失败 1 次", report.analysis_evidence(cur)["knowledge-zh.history"])
        del data["case_outcomes"]
        data["metrics"]["answer_correctness"] = .8
        data["rgb"]["noise"] = dict(passed=300, total=300)
        self.write("knowledge-zh-final", data)
        self.assertIsNone(report.bench_lookup(self.card(first))["knowledge-zh"]["overview"]["value"])

    def test_rgb_zero_hits_are_scored_and_failed_requests_are_excluded(self):
        self.write("knowledge-zh-final", {
            "samples": 2, "errors": 1,
            "case_outcomes": {"knowledge-zh.answer_hit": [["a", "", False], ["b", "", None]]}})
        rgb = report.bench_lookup(self.card())["knowledge-zh"]
        self.assertEqual(rgb["scoring_status"], "execution_error")
        self.assertEqual(report.annotated_score(rgb["overview"]), "0%（参考 1/500）")
        self.assertEqual(rgb["missing_judgments"], 0)

    def write_partial_aggregates(self):
        self.write("knowledge-zh-final", {
            "controlled_runs": 800, "controlled_graded": 799,
            "samples": 500, "retrieval_graded": 480, "metrics": {"answer_correctness": .43},
            "case_outcomes": {"knowledge-zh.answer_hit": [[str(i), "", i < 450 if i < 493 else None]
                                                           for i in range(500)]},
            "metric_shards": {"answer_correctness": {"s1": 493}},
            "rgb": {"noise": {"passed": 250, "total": 299}, "reject": {"passed": 300, "total": 300},
                    "integrate": {"passed": 85, "total": 100}, "fact_detection": {"passed": 75, "total": 100}},
            "controlled_failures": [{"id": "x", "mode": "noise", "shard": "shard-1", "error": "rate_limited"}]})
        self.write("memory-final", {
            "questions": 5, "graded_questions": 4, "expected_questions": 5, "execution_errors": 1,
            "by_category": {"single-hop": {"count": 3, "official_score": .5},
                            "adversarial": {"count": 1, "official_score": 0}}})

    def test_reference_uses_each_metrics_own_denominator(self):
        self.write_partial_aggregates()
        card = self.card()
        for render in (report.render_html, report.render_markdown):
            text = render(card)
            for expected in ("91.28%（参考 493/500）", "83.61% · 250 / 299", "799 / 800", "0.375（参考 4/5）"):
                self.assertIn(expected, text)

    def test_locomo_execution_failures_are_not_empty_answers(self):
        self.write("memory-final", dict(questions=3, expected_questions=3, graded_questions=2,
                                        execution_errors=1, empty_answers=1, official_score=.5))
        collector = report.Collector(self.root, "memory-final", core=True)
        report.collect_memory(collector)
        self.assertEqual(next(m["value"] for m in collector.metrics if m["id"] == "memory-locomo.empty_rate"), 50)
        memory = report.bench_lookup(self.card())["memory-locomo"]
        self.assertEqual((memory["execution_errors"], memory["missing_judgments"]), (1, 0))
        self.assertTrue(memory["overview"]["is_reference"])
        self.assertEqual(memory["overview"]["display"], "0.500")

    def test_locomo_checks_never_change_official_or_reference_scores(self):
        for partial in (False, True):
            if partial:
                self.write_partial_aggregates()
            before = report.bench_lookup(self.card())["memory-locomo"]
            data = self.read("memory-final")
            data["memory_checks"] = {
                "extraction_coverage": dict(passed=2, graded=3, total=4),
                "retrieval_recall": dict(passed=0, graded=2, total=2),
                "semantic_accuracy": dict(passed=0, graded=0, total=3)}
            self.write("memory-final", data)
            card = self.card()
            after = report.bench_lookup(card)["memory-locomo"]
            for key in ("overview", "scoring_status", "coverage_counts"):
                self.assertEqual(before[key], after[key])
            if not partial:
                metrics = report.metric_lookup(card)
                self.assertFalse(metrics["memory-locomo.extraction_coverage"]["headline"])
                self.assertEqual(metrics["memory-locomo.retrieval_recall"]["value"], 0)
                self.assertNotIn("memory-locomo.semantic_accuracy", metrics)
            for render in (report.render_html, report.render_markdown):
                text = render(card)
                for value in ("记忆提取覆盖率", "66.67% · 2 / 3 · 未评 1", "记忆检索召回率",
                              "0% · 0 / 2", "语义回答正确率", "— · 未评 3"):
                    self.assertIn(value, text)

    def memory_card(self, rows, previous=None):
        data = self.read("memory-final")
        data["memory_verdicts"] = rows
        data["memory_checks"] = {
            key: dict(passed=sum(v is True for _, _, v in items),
                      graded=sum(type(v) is bool for _, _, v in items), total=len(items))
            for key, items in rows.items()}
        self.write("memory-final", data)
        return self.card(previous)

    def test_memory_history_uses_each_checks_common_verdicts(self):
        before = self.memory_card({
            "extraction_coverage": [["a", "1", True], ["b", "1", False], ["a", "2", None]],
            "retrieval_recall": [["a", "1", False], ["a", "2", True], ["a", "3", None]],
            "semantic_accuracy": [["a", "1", True], ["b", "1", False]]})
        rows = {
            "extraction_coverage": [["a", "2", False], ["b", "1", True], ["a", "1", True]],
            "retrieval_recall": [["a", "3", False], ["a", "2", None], ["a", "1", True]],
            "semantic_accuracy": [["a", "1", None], ["b", "1", False]]}
        card = self.memory_card(rows, before)
        metrics = report.metric_lookup(card)
        for name, n, old, new, delta in [("extraction_coverage", 2, 1, 2, 50),
                                         ("retrieval_recall", 1, 0, 1, 100),
                                         ("semantic_accuracy", 1, 0, 0, 0)]:
            m = metrics["memory-locomo." + name]
            pair = m["paired"]
            self.assertEqual((pair["n"], pair["prev_passed"], pair["passed"], m["delta"]), (n, old, new, delta))
        self.assertEqual(metrics["memory-locomo.official_score"]["delta"], 0)
        for render in (report.render_html, report.render_markdown):
            text = render(card)
            for value in ("共同有效 2 条", "2/2 · 100.00%", "原始 1/2 · 50.00% · 未评 1",
                          "原始 2/3 · 66.67% · 未评 0", "+50.00 个百分点", "原始 +16.67 个百分点"):
                self.assertIn(value, text)
        self.assertIn('class="current" style="left:0.0000%;width:100.0000%"', report.render_html(card))
        # A third build can use the item that was ungraded in the first one.
        again = report.metric_lookup(self.memory_card(rows, card))["memory-locomo.extraction_coverage"]
        self.assertEqual((again["paired"]["n"], again["prev_n"], again["prev_passed"], again["delta"]), (3, 3, 2, 0))

    def test_memory_history_requires_matching_verdicts_and_dataset(self):
        key = "memory-locomo.semantic_accuracy"
        before = self.memory_card({"semantic_accuracy": [["a", "1", True]]})
        after = {"semantic_accuracy": [["b", "1", True]]}
        m = report.metric_lookup(self.memory_card(after, before))[key]
        self.assertIsNone(m["delta"])
        self.assertEqual(m["comparison_reason"], "无共同有效样本")
        del report.bench_lookup(before)["memory-locomo"]["memory_verdicts"]
        card = self.memory_card(after, before)
        m = report.metric_lookup(card)[key]
        self.assertIsNone(m["delta"])
        self.assertEqual(m["comparison_reason"], "缺少逐条判分")
        for render in (report.render_html, report.render_markdown):
            text = render(card)
            self.assertIn("缺少逐条判分", text)
            self.assertEqual(text.count("原始 1/1 · 100.00% · 未评 0"), 2)
        before = self.memory_card(after)
        report.bench_lookup(before)["memory-locomo"]["sample_ids"].append("a/1")
        metrics = report.metric_lookup(self.memory_card(after, before))
        self.assertEqual(metrics[key]["paired"]["n"], 1)
        self.assertEqual(metrics["memory-locomo.official_score"]["comparison_reason"], "题集不同或未记录")
        self.meta["locomo_commit"] = "other"
        m = report.metric_lookup(self.memory_card(after, before))[key]
        self.assertEqual(m["comparison_reason"], "数据版本或配置不同")

    def write_partial_verdicts(self):
        data = self.read("go-benchmarks-report")
        data["benchmarks"]["toolsearch"]["modes"]["keyword"].update(execution_errors=1, score=None)
        data["case_outcomes"]["toolsearch.mode_keyword"][0][2] = None
        data["case_outcomes"]["toolsearch.mode_dispatch"][0][2] = False
        data["case_outcomes"]["anthropic_skills.agent_suite"].append(["failed", "doc", None])
        data["benchmarks"]["anthropic_skills"]["agent_execution"] = "error"
        self.write("go-benchmarks-report", data)
        self.write("gaia", {"total": 3, "graded_cases": 2, "passed": 1, "accuracy": 100/3,
                            "execution_errors": 1, "timed_out": 1,
                            "case_outcomes": {"gaia.accuracy": [
                                ["ok", "1", True], ["timeout", "1", False], ["error", "1", None]]}})

    def test_partial_verdict_rates_keep_wrong_answers_and_exclude_execution_errors(self):
        self.write_partial_verdicts()
        card = self.card()
        benches = report.bench_lookup(card)
        for bid, expected in (("toolsearch", "50.00%（参考 2/3）"), ("anthropic_skills", "0%（参考 1/2）"),
                              ("gaia", "50.00%（参考 2/3）")):
            self.assertEqual(report.annotated_score(benches[bid]["overview"]), expected)
            self.assertNotIn(benches[bid]["primary_metric"], report.metric_lookup(card))

    def test_skillcraft_compares_evolution_verdicts_even_with_incomplete_arm_pairs(self):
        original = self.full_skillcraft()
        good = self.card()
        self.assertAlmostEqual(report.bench_lookup(good)["skillcraft"]["overview"]["value"], 100 / 126)
        for n, mismatch in ((108, False), (126, True)):
            with self.subTest(n=n):
                data = json.loads(json.dumps(original))
                data["baseline_tasks"] = data["evolution_tasks"] = data["expected_tasks"] = n
                for arm, _ in report.SKILLCRAFT_ARMS:
                    data["arm_counts"][arm]["graded_tasks"] = n
                    del data["case_outcomes"]["skillcraft." + arm + "_pass"][n:]
                if mismatch:
                    data["case_outcomes"]["skillcraft.baseline_pass"][-1][1] = "changed-seed"
                self.write("skillcraft-final", data)
                card = self.card(good)
                sk = report.bench_lookup(card)["skillcraft"]
                self.assertEqual(sk["coverage_counts"]["planned"], 252)
                self.assertAlmostEqual(sk["overview"]["value"], 100 / n)
                self.assertEqual((sk["overview"]["graded"], sk["overview"]["planned"]), (n, 126))
                self.assertAlmostEqual(sk["overview"]["previous"], 100 / n)
                self.assertEqual(sk["reference_history"]["matched"], n)
                self.assertEqual(sk["overview"]["delta"], 0)
                self.assertNotIn("skillcraft.evolution_pass", report.metric_lookup(card))
                self.assertNotIn("skillcraft.pairs", report.analysis_evidence(card))

    def test_activation_reference_compares_overlapping_verdicts_only(self):
        old = self.card()
        data = self.read("go-benchmarks-report")
        data["benchmarks"]["activationbench"].update(tasks=90, execution_errors=141, rate_limited=141,
                                                     static_pass_rate=35/90, dynamic_pass_rate=4/90)
        for arm, n in (("static", 35), ("dynamic", 4)):
            data["case_outcomes"]["activationbench." + arm] = [
                [str(i), "1", True if i < n else None] for i in range(90)]
        self.write("go-benchmarks-report", data)
        card = self.card(old)
        ab = report.bench_lookup(card)["activationbench"]
        self.assertEqual(ab["paired"], 4)
        self.assertEqual(ab["overview"]["value"], 100)
        self.assertIsNone(ab["overview"]["previous"])
        self.assertIsNone(ab["overview"]["delta"])
        self.assertNotIn("activationbench.dynamic", report.metric_lookup(card))
        self.assertNotIn("activationbench.compare", report.analysis_evidence(card))
        self.assertNotIn("activationbench", report.analysis_evidence(card))
        for render in (report.render_html, report.render_markdown):
            text = render(card)
            for value in ("100%（参考 4/90）", "100% · 35 / 35", "39 / 180", "HTTP 429 限流 141 次"):
                self.assertIn(value, text)
        data["benchmarks"]["activationbench"].update(execution_errors=0, rate_limited=0,
                                                     static_pass_rate=1, dynamic_pass_rate=1)
        for arm in ("static", "dynamic"):
            for row in data["case_outcomes"]["activationbench." + arm]:
                row[2] = True
        self.write("go-benchmarks-report", data)
        new = self.card(card)
        history = report.bench_lookup(new)["activationbench"]["reference_history"]
        self.assertEqual((history["matched"], history["prev_n"], history["n"]), (4, 4, 90))
        self.assertEqual((history["prev"], history["value"], history["delta"]), (100, 100, 0))
        self.assertIn("共同有效 4 条", report.analysis_evidence(new)["activationbench.history"])

    def test_one_throttled_case_does_not_hide_history_or_change_the_next_baseline(self):
        data = self.read("go-benchmarks-report")
        ab = data["benchmarks"]["activationbench"]
        ab.update(tasks=3, dynamic_pass_rate=1/3, execution_errors=1, rate_limited=1)
        data["case_outcomes"]["activationbench.static"] = [[str(i), "1", True] for i in range(3)]
        rows = [["0", "1", True], ["1", "1", False], ["2", "1", None]]
        data["case_outcomes"]["activationbench.dynamic"] = rows
        self.write("go-benchmarks-report", data)
        first = self.card()
        rows[1][2], rows[2][2] = True, False
        ab.update(dynamic_pass_rate=2/3, execution_errors=0, rate_limited=0)
        self.write("go-benchmarks-report", data)
        second = self.card(first)
        view = report.bench_lookup(second)["activationbench"]["overview"]
        self.assertEqual((view["previous"], view["value"], view["delta"]), (50, 100, 50))
        self.assertAlmostEqual(view["raw_value"], 200/3)
        for render in (report.render_html, report.render_markdown):
            text = render(second)
            self.assertIn("共同有效 2 条", text)
            self.assertIn("66.67%", text)
        third = self.card(second)
        self.assertAlmostEqual(report.bench_lookup(third)["activationbench"]["overview"]["previous"], 200/3)

    def test_partial_retail_pass_hat_weights_tasks_not_simulations(self):
        data = self.read("tau-final")
        rows = [["a", "trial 0", True], ["a", "trial 1", True],
                ["b", "trial 0", False], ["b", "trial 1", None]]
        data.update(case_outcomes={"tau-retail.pass_hat_1": rows}, pass_hat_ks={"1": .5})
        self.write("tau-final", data)
        first = self.card()
        rows[1][2] = False
        data["pass_hat_ks"]["1"] = .25
        self.write("tau-final", data)
        current = self.card(first)
        history = report.bench_lookup(current)["tau-retail"]["reference_history"]
        self.assertEqual((history["prev"], history["value"], history["matched"]), (.5, .25, 3))
        self.assertIn("按 2 个任务等权平均", history["basis"])
        self.assertIn("-25.00 个百分点", report.render_markdown(current))
        self.assertNotIn("tau-retail.history", report.analysis_input(current)["regression_sources"])
        self.meta["tau2_commit"] = "another"
        self.assertIsNone(report.bench_lookup(self.card(first))["tau-retail"]["overview"]["previous"])

    def test_aggregate_history_uses_valid_counts_and_honors_metric_settings(self):
        self.lme(True)
        first = self.card()
        self.lme(False)
        current = self.card(first)
        history = report.bench_lookup(current)["summary-lme"]["reference_history"]
        self.assertEqual((history["prev_n"], history["n"], history["delta"]), (2, 1, 50))
        self.assertIn("汇总对比", report.render_html(current))
        self.lme(False, 128)
        self.assertIsNone(report.bench_lookup(self.card(first))["summary-lme"]["overview"]["previous"])

    def test_different_ungraded_cases_do_not_become_improvements_or_regressions(self):
        data = self.full_skillcraft()
        rows = data["case_outcomes"]["skillcraft.evolution_pass"]
        rows[1][2] = None
        data["arm_counts"]["evolution"].update(graded_tasks=125, ungraded_tasks=1)
        self.write("skillcraft-final", data)
        first = self.card()
        rows[0][2], rows[1][2] = None, True
        self.write("skillcraft-final", data)
        card = self.card(first)
        sk = report.bench_lookup(card)["skillcraft"]
        self.assertEqual(sk["reference_history"]["matched"], 124)
        self.assertAlmostEqual(sk["overview"]["raw_value"], 100 / 125)
        self.assertEqual((sk["overview"]["previous"], sk["overview"]["value"], sk["overview"]["delta"]), (0, 0, 0))
        group = card["case_comparison"]["groups"]["skillcraft.evolution_pass"]
        self.assertEqual((group["new_pass"], group["new_fail"]), ([], []))
        self.meta["skillcraft_commit"] = "changed"
        self.assertIsNone(report.bench_lookup(self.card(first))["skillcraft"]["overview"]["previous"])

    def test_partial_go_and_gaia_use_their_primary_case_series(self):
        self.write_partial_verdicts()
        first = self.card()
        card = self.card(first)
        for bid, n in (("toolsearch", 2), ("anthropic_skills", 1), ("gaia", 2)):
            b = report.bench_lookup(card)[bid]
            self.assertEqual(b["reference_history"]["matched"], n)
            self.assertEqual(b["overview"]["delta"], 0)
        self.meta["model"] = "other"
        self.assertNotIn("gaia.history", report.analysis_evidence(self.card(first)))

    def test_partial_rgb_pairs_valid_answers_while_locomo_compares_aggregates(self):
        self.write_partial_aggregates()
        first = self.card()
        data = self.read("knowledge-zh-final")
        rows = data["case_outcomes"]["knowledge-zh.answer_hit"]
        rows[0][2], rows[-1][2] = None, False
        self.write("knowledge-zh-final", data)
        current = self.card(first)
        rgb = report.bench_lookup(current)["knowledge-zh"]
        self.assertEqual((rgb["reference_history"]["matched"], rgb["overview"]["delta"]), (492, 0))
        self.assertIn("共同有效 492 条", report.analysis_evidence(current)["knowledge-zh.history"])
        memory = report.bench_lookup(current)["memory-locomo"]
        self.assertEqual((memory["reference_history"]["n"], memory["overview"]["delta"]), (4, 0))
        self.assertIn("汇总对比", report.analysis_evidence(current)["memory-locomo.history"])
        report.bench_lookup(first)["memory-locomo"]["sample_ids"] = ["other"]
        self.assertNotIn("memory-locomo.history", report.analysis_evidence(self.card(first)))

    def test_activation_without_any_verdict_stays_in_details(self):
        old = self.card()
        data = self.read("go-benchmarks-report")
        # The provider may still publish numeric rates even when requests failed.
        data["benchmarks"]["activationbench"].update(execution_errors=2, rate_limited=2)
        for arm in ("static", "dynamic"):
            data["case_outcomes"]["activationbench." + arm][0][2] = None
        self.write("go-benchmarks-report", data)
        card = self.card(old)
        ab = report.bench_lookup(card)["activationbench"]
        self.assertEqual((ab["scoring_status"], ab["paired"]), ("execution_error", 0))
        self.assertIsNone(ab["overview"]["value"])
        self.assertIsNone(ab["overview"]["previous"])
        self.assertIsNone(ab["overview"]["delta"])
        self.assertFalse(any(m["bench"] == "activationbench" for m in card["metrics"]))
        self.assertNotIn("activationbench.dynamic", card["case_comparison"]["groups"])
        self.assertEqual(report.bench_lookup(card)["toolsearch"]["overview"]["delta"], 0)
        self.assertNotIn("HTTP 429", card["conclusions"]["verdict"])
        self.assertNotIn("ActivationBench", "".join(card["conclusions"]["lines"]))
        ai = report.analysis_input(card)
        self.assertNotIn("activationbench", json.dumps(ai))
        with self.assertRaises(ValueError):
            report.validate_analysis({"benefits": [], "concerns": [
                {"title": "配对不足", "analysis": "静态和动态均无通过项。", "evidence": ["activationbench"]}],
                "actions": []}, ai)
        for render in (report.render_html, report.render_markdown):
            text = render(card)
            self.assertIn("HTTP 429", text)
            self.assertNotIn("动态通过率", text)

    def test_missing_result_is_not_a_judging_error(self):
        self.write("tau-final", {"status": "missing"})
        card = self.card()
        benches = report.bench_lookup(card)
        self.assertEqual(benches["tau-retail"]["scoring_status"], "missing")
        self.assertIsNone(benches["tau-retail"]["overview"]["value"])
        self.assertEqual(benches["gaia"]["scoring_status"], "complete")
        ai = report.analysis_input(card)
        self.assertNotIn("tau-retail", ai["evidence"])
        self.assertIn("1 项缺少结果", report.render_html(card))

    def test_distinguish_judge_failures_from_errors_and_valid_empty_answers(self):
        tau = self.read("tau-final")
        tau.update(judge_errors=1)
        self.write("tau-final", tau)
        memory = self.read("memory-final")
        memory.update(extraction_errors=19)
        self.write("memory-final", memory)
        lme = self.read("summary-lme-final")
        lme["summary"]["missing"] = {"execution": 1}
        self.write("summary-lme-final", lme)
        card = self.card()
        benches = report.bench_lookup(card)
        self.assertEqual(benches["tau-retail"]["scoring_status"], "blocked")
        self.assertEqual(benches["tau-retail"]["execution_errors"], 0)
        self.assertEqual(benches["summary-lme"]["scoring_status"], "execution_error")
        self.assertNotIn("summary-lme", report.analysis_evidence(card))
        self.assertEqual(benches["memory-locomo"]["overview"]["display"], "0.000")
        self.assertTrue(benches["memory-locomo"]["overview"]["is_reference"])
        self.assertEqual(benches["memory-locomo"]["missing_judgments"], 0)
        self.assertEqual(benches["memory-locomo"]["empty_answers"], 1)
        self.assertIn("记忆提取失败 19 次", report.render_markdown(card))

    def test_missing_baseline_message_ends_before_next_ci_command(self):
        card = self.card()
        _, card["baseline"] = report.load_baseline(None, None, card["run"])
        self.assertTrue(report.render_markdown(card).endswith("\n"))

    def test_no_artifacts_or_baseline(self):
        self.meta["model"] = '<script>alert("test")</script>'
        card = report.build_scorecard(self.root / "nothing", None, self.meta, 2)
        self.assertEqual(card["conclusions"]["counts"]["missing"], 9)
        with patch.object(report, "request_analysis") as ask:
            report.add_analysis(card)
            ask.assert_not_called()
        html = report.render_html(card)
        self.assertNotIn('<script>alert(', html)
        self.assertNotIn('class="column current"', html)
        self.assertIn("9 项缺少结果", report.render_markdown(card))
