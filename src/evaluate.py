"""Heuristic evaluation harness for labeled question and context samples."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_PATH = PROJECT_ROOT / "data" / "eval_samples.json"
RESULTS_PATH = PROJECT_ROOT / "data" / "eval_results.json"


def evaluate(samples: list[dict]) -> dict:
    results = []
    for sample in samples:
        answer = sample.get("answer", "").lower()
        contexts = " ".join(context.lower() for context in sample.get("contexts", []))
        grounded = bool(contexts and answer and all(token in contexts for token in answer.split()[:5]))
        relevant = bool(contexts and any(term in contexts for term in sample.get("question", "").lower().split()))
        results.append(
            {
                "question": sample.get("question", ""),
                "expected_route": sample.get("expected_route"),
                "predicted_route": sample.get("predicted_route"),
                "faithfulness": 1.0 if grounded else 0.0,
                "relevancy": 1.0 if relevant else 0.0,
            }
        )
    sample_count = len(results)
    return {
        "sample_count": sample_count,
        "metrics": {
            "faithfulness": (
                sum(item["faithfulness"] for item in results) / sample_count
                if sample_count
                else None
            ),
            "relevancy": (
                sum(item["relevancy"] for item in results) / sample_count
                if sample_count
                else None
            ),
        },
        "results": results,
    }


def load_samples(samples_path: Path = SAMPLES_PATH) -> list[dict]:
    if not samples_path.exists():
        return []
    with samples_path.open(encoding="utf-8") as samples_file:
        samples = json.load(samples_file)
    if not isinstance(samples, list) or any(not isinstance(sample, dict) for sample in samples):
        raise ValueError(f"{samples_path} must contain a JSON array of sample objects")
    return samples


def save_results(report: dict, results_path: Path = RESULTS_PATH) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    evaluation_report = evaluate(load_samples())
    save_results(evaluation_report)
    print(json.dumps(evaluation_report))
