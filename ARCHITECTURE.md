# Architecture

## Dual-Mode Abstraction (`APP_MODE=local | prod`)

- **Local (`local`)**: embedded Qdrant (`./data/qdrant`) + in-process async ingestion runner + Hong Kong MySQL 8.4 (`rag_hub_dev`).
- **Production (`prod`)**: Korea Azure 2C4G Docker Compose (`nginx` with SSE zero-buffering + `app` + `worker` (ARQ) + `redis` + `qdrant`) + Hong Kong MySQL 8.4 (`rag_hub_prod`).

## Core Data Flows

1. **Ingestion**: `UPLOADED -> PARSING -> CHUNKING -> EMBEDDING -> INDEXED / FAILED` with `file_sha256` deduplication and Parent-Child chunking.
2. **Hybrid Retrieval**: Qdrant dense search + Chinese `jieba` BM25 -> RRF fusion -> Bailian `gte-rerank` -> Parent-chunk expansion (mandatory `kb_id` tenant filter).
3. **Agentic Chat**: Pydantic AI multi-turn agent with `search_knowledge_base`, `compare_documents`, and `audit_marketing_copy` tools, SSE streaming, citations, refusal threshold, and persisted `tool_traces`.
4. **Eval Harness**: versioned `eval_cases` + A/B `eval_runs` with independent per-metric thresholds (`Recall@5`, `MRR`, `Faithfulness`, `Answer Relevance`) and `min` tracking.
