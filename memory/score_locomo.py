"""Score the Go runner's QA output with the pinned snap-research/locomo evaluator."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from locomo_evaluation import eval_question_answering


def score(data, conversations):
    categories = defaultdict(list)
    scores = []
    for sample in data["sample_results"]:
        # The Go loader uses the one-based position, not the source conv-N identifier.
        index = int(sample["sample_id"].rsplit("_", 1)[1]) - 1
        source = conversations[index]["qa"]
        rows = sample["qa_results"]
        if len(source) != len(rows):
            raise ValueError("Incomplete LoCoMo sample")
        inputs = []
        for qa, row in zip(source, rows):
            if qa["question"] != row["question"]:
                raise ValueError("Question mismatch: " + row["question_id"])
            # Category 5 checks refusal phrases and does not use the distractor.
            inputs.append(dict(category=qa["category"], answer=qa.get("answer", ""),
                               prediction=row["predicted"]))
        values, _, _ = eval_question_answering(inputs)
        for row, value in zip(rows, values):
            row["metrics"]["official_score"] = float(value)
            categories[row["category"]].append(float(value))
            scores.append(float(value))
    data["summary"]["official_score"] = mean(scores)
    for name, values in categories.items():
        data["by_category"][name]["official_score"] = mean(values)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = json.loads(path.read_text(encoding="utf-8"))
    score(data, json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
