from app.eval.metrics import (
    GateThresholds,
    compute_mrr,
    compute_recall_at_k,
    summarize_eval_cases,
)


def test_retrieval_metrics() -> None:
    assert compute_recall_at_k(["d2", "d1", "d3"], ["d1", "d3"], k=5) == 1.0
    assert compute_mrr(["d2", "d1", "d3"], ["d1"]) == 0.5


def test_independent_gate_catches_low_min_faithfulness() -> None:
    rows = [
        {
            "recall_at_5": 1.0,
            "mrr": 1.0,
            "faithfulness": 0.98,
            "answer_relevance": 0.95,
            "latency_ms": 400.0,
        },
        {
            "recall_at_5": 1.0,
            "mrr": 1.0,
            "faithfulness": 0.30,
            "answer_relevance": 0.95,
            "latency_ms": 500.0,
        },
    ]
    summary = summarize_eval_cases(rows, GateThresholds())
    assert summary["gate_passed"] is False
    checks = summary["checks"]
    assert isinstance(checks, dict)
    assert checks["faithfulness_min"] is False
