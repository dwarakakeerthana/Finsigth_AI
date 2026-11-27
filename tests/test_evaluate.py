import json

from src.evaluate import evaluate, load_samples, save_results


def test_evaluate_returns_no_scores_for_empty_samples():
    report = evaluate([])

    assert report["sample_count"] == 0
    assert report["metrics"] == {"faithfulness": None, "relevancy": None}
    assert report["results"] == []


def test_evaluate_records_per_sample_scores_and_routes():
    report = evaluate(
        [
            {
                "question": "What is revenue growth?",
                "answer": "Revenue increased",
                "contexts": ["Revenue increased during the year."],
                "expected_route": "rag",
                "predicted_route": "rag",
            }
        ]
    )

    assert report["sample_count"] == 1
    assert report["metrics"] == {"faithfulness": 1.0, "relevancy": 1.0}
    assert report["results"][0]["question"] == "What is revenue growth?"
    assert report["results"][0]["expected_route"] == "rag"
    assert report["results"][0]["predicted_route"] == "rag"


def test_load_and_save_evaluation_json(tmp_path):
    samples_path = tmp_path / "eval_samples.json"
    samples_path.write_text('[{"question": "Example"}]', encoding="utf-8")

    assert load_samples(samples_path) == [{"question": "Example"}]

    results_path = tmp_path / "nested" / "eval_results.json"
    report = evaluate(load_samples(samples_path))
    save_results(report, results_path)

    assert json.loads(results_path.read_text(encoding="utf-8")) == report
