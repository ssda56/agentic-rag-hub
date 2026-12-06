from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GateThresholds:
    recall_at_k_min_mean: float = 0.85
    mrr_min_mean: float = 0.75
    faithfulness_min_mean: float = 0.90
    faithfulness_min_floor: float = 0.60
    relevance_min_mean: float = 0.85


def compute_recall_at_k(retrieved_docs: list[str], expected_docs: list[str], k: int = 5) -> float:
    if not expected_docs:
        return 1.0
    top_k = set(retrieved_docs[:k])
    expected = set(expected_docs)
    return len(top_k & expected) / len(expected)


def compute_mrr(retrieved_docs: list[str], expected_docs: list[str]) -> float:
    if not expected_docs:
        return 1.0
    expected = set(expected_docs)
    for rank, doc_id in enumerate(retrieved_docs, start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def summarize_eval_cases(
    rows: list[dict[str, float]],
    thresholds: GateThresholds | None = None,
) -> dict[str, object]:
    """Aggregate per-metric mean/min/P95 and evaluate independent thresholds (no blended avg)."""
    gate = thresholds or GateThresholds()
    if not rows:
        return {"count": 0, "gate_passed": False, "metrics": {}}

    df = pd.DataFrame(rows)
    metrics: dict[str, dict[str, float]] = {}
    for col in ("recall_at_5", "mrr", "faithfulness", "answer_relevance"):
        if col in df.columns:
            arr = df[col].to_numpy(dtype=float)
            metrics[col] = {
                "mean": round(float(np.mean(arr)), 4),
                "min": round(float(np.min(arr)), 4),
            }

    if "latency_ms" in df.columns:
        lat = df["latency_ms"].to_numpy(dtype=float)
        metrics["latency_ms"] = {
            "mean": round(float(np.mean(lat)), 1),
            "p95": round(float(np.percentile(lat, 95)), 1),
        }

    if "ttft_ms" in df.columns:
        ttft = df["ttft_ms"].to_numpy(dtype=float)
        metrics["ttft_ms"] = {
            "mean": round(float(np.mean(ttft)), 1),
            "p95": round(float(np.percentile(ttft, 95)), 1),
        }

    if "refusal_correct" in df.columns:
        refusal_series = df["refusal_correct"].dropna()
        if len(refusal_series) > 0:
            ref_arr = refusal_series.to_numpy(dtype=float)
            metrics["refusal_accuracy"] = {
                "mean": round(float(np.mean(ref_arr)), 4),
                "min": round(float(np.min(ref_arr)), 4),
            }

    checks = {
        "recall_at_5": metrics.get("recall_at_5", {}).get("mean", 0.0) >= gate.recall_at_k_min_mean,
        "mrr": metrics.get("mrr", {}).get("mean", 0.0) >= gate.mrr_min_mean,
        "faithfulness_mean": (
            metrics.get("faithfulness", {}).get("mean", 0.0) >= gate.faithfulness_min_mean
        ),
        "faithfulness_min": (
            metrics.get("faithfulness", {}).get("min", 0.0) >= gate.faithfulness_min_floor
        ),
        "answer_relevance": (
            metrics.get("answer_relevance", {}).get("mean", 0.0) >= gate.relevance_min_mean
        ),
    }
    return {
        "count": len(rows),
        "metrics": metrics,
        "checks": checks,
        "gate_passed": all(checks.values()),
    }
