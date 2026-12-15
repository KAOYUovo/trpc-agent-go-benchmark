import json
import unittest
from unittest.mock import patch

import locomo_diagnostics as checks


SOURCE = {"conversation": {"session_1_date_time": "8 May 2023"},
          "observation": {"session_1_observation": {"A": [
              ["A adopted a cat.", "D1:1"], ["A lives in Paris.", ["D1:2", "D1:3"]]]}}}


def question(qid, **overrides):
    return dict({"question_id": qid, "category": "multi-hop", "question": "Where?",
                 "expected": "Paris", "predicted": "In Paris"}, **overrides)


def search(*ids):
    return {"tool_calls": [{"name": "memory_search", "result": json.dumps({
        "results": [{"id": key, "memory": key, "score": .8} for key in ids]})}]}


class LoCoMoDiagnosticsTest(unittest.TestCase):
    def test_memory_sources_are_separate_and_multiple_searches_count_once(self):
        sample = {"memory_snapshot": [{"memory": {"memory": "Stored only"}}],
                  "qa_results": [question("q", steps=[search("a"), search("a", "b")]),
                                 question("refusal", category="adversarial", predicted="I don't know")]}
        with patch.object(checks, "request_judgments", side_effect=[
                {"1": True, "2": False}, {"1": False}, {"1": True, "2": True}]) as judge:
            scored = checks.diagnose(sample, SOURCE)
        self.assertEqual(list(scored["extraction_coverage"].values()), [True, False])
        self.assertEqual(scored["retrieval_recall"], {"q": False})
        self.assertEqual(scored["semantic_accuracy"], {"q": True, "refusal": True})
        facts, evidence, answers = [call.args[1] for call in judge.call_args_list]
        self.assertEqual(facts["memories"], [{"memory": "Stored only"}])
        self.assertEqual(evidence["items"]["1"]["evidence"], [{"memory": "a"}, {"memory": "b"}])
        self.assertNotIn("response", evidence["items"]["1"])
        self.assertNotIn("evidence", answers["items"]["1"])

    def test_misses_and_ungraded_outcomes_are_distinct(self):
        sample = {"qa_results": [question("empty", predicted=" "), question("no_hits", steps=[search()]),
                                 question("failed", execution_error=True), question("bad_trace", steps=[
                                     {"tool_calls": [{"name": "memory_search", "result": "invalid"}]}])]}
        with patch.object(checks, "request_judgments", return_value={"1": False, "2": "true"}) as judge:
            scored = checks.diagnose(sample, SOURCE)
        judge.assert_called_once()
        self.assertEqual(list(scored["extraction_coverage"].values()), [None, None])
        self.assertEqual(scored["retrieval_recall"],
                         {"empty": False, "no_hits": False, "failed": None, "bad_trace": None})
        self.assertEqual(scored["semantic_accuracy"],
                         {"empty": False, "no_hits": False, "failed": None, "bad_trace": None})

    def test_failed_batch_does_not_shift_or_erase_later_verdicts(self):
        with patch.object(checks, "request_judgments", side_effect=[TimeoutError(), {"2": True}]):
            scored = checks.judge(checks.SEMANTIC, {i: {} for i in range(checks.BATCH_SIZE + 2)})
        self.assertEqual(list(scored.values()), [None] * (checks.BATCH_SIZE + 1) + [True])

    def test_successful_empty_snapshot_has_zero_coverage(self):
        scored = checks.diagnose({"memory_snapshot": [], "qa_results": []}, SOURCE)
        self.assertEqual(list(scored["extraction_coverage"].values()), [False, False])
