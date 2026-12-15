import unittest
from unittest.mock import Mock, patch


class LoCoMoScoringTest(unittest.TestCase):
    def test_failed_requests_are_ungraded_but_empty_answers_count(self):
        evaluator = Mock()
        evaluator.eval_question_answering.return_value = ([0, 1], [], [])
        with patch.dict("sys.modules", locomo_evaluation=evaluator):
            from score_locomo import score

        source = [{"question": str(i), "category": 4, "answer": "cat"} for i in range(3)]
        rows = [dict(question=str(i), category="single-hop", predicted=answer, metrics={})
                for i, answer in enumerate(["", "", "cat"])]
        rows[1]["execution_error"] = True
        data = {"sample_results": [{"sample_id": "locomo10_1", "qa_results": rows}],
                "summary": {}, "by_category": {"single-hop": {}}}
        score(data, [{"qa": source}])
        self.assertEqual([q["metrics"]["official_score"] for q in rows], [0, None, 1])
        self.assertEqual(data["summary"]["official_score"], .5)
        self.assertEqual(data["by_category"]["single-hop"]["official_score"], .5)

        for row in rows:
            row["execution_error"] = True
        score(data, [{"qa": source}])
        evaluator.eval_question_answering.assert_called_once()
        self.assertIsNone(data["summary"]["official_score"])
        self.assertIsNone(data["by_category"]["single-hop"]["official_score"])
