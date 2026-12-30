import json
import os
import time
from pathlib import Path
from typing import Dict, List
import requests

API_URL = os.getenv("EVAL_API_URL", "http://localhost:8000/chat")
DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
REPORT_PATH = Path(__file__).parent / "report.json"

MODES = [
    {"name": "Vector Only", "use_vector": True, "use_graph": False, "use_neo4j": False},
    {"name": "NetworkX Only", "use_vector": False, "use_graph": True, "use_neo4j": False},
    {"name": "Hybrid (Vector+NX)", "use_vector": True, "use_graph": True, "use_neo4j": False},
]


def keyword_recall(answer: str, expected_keywords: List[str]) -> float:
    if not expected_keywords:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lower)
    return round(hits / len(expected_keywords), 2)


def run_evals() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    report: Dict[str, List[Dict]] = {}

    print(f"Running {len(dataset)} eval cases across {len(MODES)} modes...\n")

    for mode in MODES:
        mode_name = mode["name"]
        mode_results = []
        print(f"=== {mode_name} ===")

        for item in dataset:
            payload = {
                "question": item["question"],
                "top_k": 4,
                "use_vector": mode["use_vector"],
                "use_graph": mode["use_graph"],
                "use_neo4j": mode["use_neo4j"],
            }
            start = time.perf_counter()
            try:
                resp = requests.post(API_URL, json=payload, timeout=90)
                latency = round(time.perf_counter() - start, 2)
                if resp.status_code == 200:
                    data = resp.json()
                    ans = data.get("answer", "")
                    recall = keyword_recall(ans, item["expected_keywords"])
                    score = data.get("score", 0)
                    retried = data.get("retried", False)
                else:
                    ans = f"HTTP {resp.status_code}"
                    recall, score, retried = 0.0, 0, False
            except Exception as e:
                latency = round(time.perf_counter() - start, 2)
                ans = f"ERROR: {e}"
                recall, score, retried = 0.0, 0, False

            result = {
                "id": item["id"],
                "category": item["category"],
                "keyword_recall": recall,
                "judge_score": score,
                "retried": retried,
                "latency_s": latency,
                "answer_preview": ans[:160].replace("\n", " "),
            }
            mode_results.append(result)
            print(
                f"  [{item['id']:<20}] recall={recall:<4} | score={score}/10 | "
                f"retried={str(retried):<5} | {latency}s"
            )

        # Summary averages (exclude guardrail blocks when averaging judge score)
        rag_items = [r for r in mode_results if r["category"] != "guardrail"]
        avg_recall = round(sum(r["keyword_recall"] for r in mode_results) / len(mode_results), 2)
        avg_score = round(sum(r["judge_score"] for r in rag_items) / max(len(rag_items), 1), 2)
        avg_latency = round(sum(r["latency_s"] for r in mode_results) / len(mode_results), 2)
        print(f"  --> AVG: recall={avg_recall}, judge_score={avg_score}/10, latency={avg_latency}s\n")

        report[mode_name] = {
            "summary": {
                "avg_keyword_recall": avg_recall,
                "avg_judge_score": avg_score,
                "avg_latency_s": avg_latency,
            },
            "cases": mode_results,
        }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full evaluation report to: {REPORT_PATH}")


if __name__ == "__main__":
    run_evals()
