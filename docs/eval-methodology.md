# RAG Evaluation Methodology

## Four Independent Metrics

1. **Recall@5** (deterministic retrieval): fraction of expected evidence documents retrieved in top-5.
2. **MRR** (deterministic retrieval): mean reciprocal rank of the first relevant evidence document.
3. **Faithfulness** (DeepSeek judge + `reason`): whether every claim in the answer is strictly supported by retrieved parent chunks.
4. **Answer Relevance** (DeepSeek judge + `reason`): whether the answer directly addresses the user question (including expected refusals).

## Gate Rules

- Never blend unrelated metrics into a single overall average.
- Enforce an independent threshold per metric AND monitor each metric's minimum (`min`) across cases so a single broken query cannot hide behind a high mean.
- Track retrieval P95 latency and TTFT via `pandas`/`numpy` alongside quality metrics.
