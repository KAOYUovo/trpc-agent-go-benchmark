"""RGB Chinese controlled runs, separate from the end-to-end RAGAS retrieval run.

Reference: chen700564/RGB@65ec39e, evalue.py (5 passages, seed 2333).
The base subset uses the authors' refined data already packaged in CI.
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def passages(row, mode):
    rng = random.Random(2333)
    positives = row["positive"]
    if mode == "noise":
        docs = positives[:2] + row["negative"][:3]
    elif mode == "reject":
        docs = row["negative"][:5]
    elif mode == "integrate":
        groups = [group.copy() for group in positives]
        for group in groups:
            rng.shuffle(group)
        # At least one passage per fact, then additional positives in round-robin order.
        docs = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
        docs = docs[:max(5, len(groups))]
        docs.extend(row["negative"][:max(0, 5 - len(docs))])
    elif mode == "fact":
        indices = rng.sample(range(len(positives)), min(len(positives), 5))
        docs = [row["positive_wrong"][i] for i in indices]
    else:
        raise ValueError(mode)
    rng.shuffle(docs)
    return docs


def grade(prediction, answer, mode):
    text = prediction.replace(" ", "")
    declined = "信息不足" in text or "insufficient information" in text
    groups = answer if isinstance(answer, list) else [answer]
    hit = not declined and all(
        any(str(a).lower() in text.lower() for a in (g if isinstance(g, list) else [g]))
        for g in groups
    )
    if mode == "fact":
        detected = "事实性错误" in text or "factual errors" in text
        # evalue.py reports ED over all questions and correction over detected errors.
        return {"fact_detection": detected, "fact_correction": (hit or declined) if detected else None}
    # At noise_rate=1 evalue.py credits either an explicit refusal or a fully correct answer.
    return {mode: hit or (mode == "reject" and declined)}


def run_case(case):
    row, mode = case
    docs = "\n".join(passages(row, mode))
    prompt = "文档：\n%s \n\n问题：\n%s" % (docs, row["query"])
    response = requests.post("http://127.0.0.1:8765/answer",
                             json={"question": prompt, "rgb_controlled": True}, timeout=300)
    response.raise_for_status()
    prediction = response.json()["answer"]
    return {"id": row["id"], "mode": mode, "prediction": prediction,
            "scores": grade(prediction, row["answer"], mode)}


def main(subset, offset, limit, output):
    filename, modes = {"zh": ("zh_refine", ["noise", "reject"]),
                       "zh_int": ("zh_int", ["integrate"]),
                       "zh_fact": ("zh_fact", ["fact"])}[subset]
    source = Path(__file__).parent / "dataset" / "rgb" / "rgb_data" / (filename + ".json")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    cases = [(row, mode) for row in rows[offset:offset+limit] for mode in modes]
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run_case, cases))
    output.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
