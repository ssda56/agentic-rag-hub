# AGENTS.md

Standing operating orders for AI coding assistants in `agentic-rag-hub`. Keep changes scoped, preserve unrelated work, and load supporting docs only as needed:

- [README.md](README.md): product scope, local zero-Docker setup, and demo dataset overview.
- [CONTRIBUTING.md](CONTRIBUTING.md): `uv` setup, verification matrix, coding standards, and release checks.
- [ARCHITECTURE.md](ARCHITECTURE.md): dual-mode local/prod design, ingestion state machine, hybrid retrieval, Pydantic AI tools, and MySQL 8.4 + Qdrant schema (read before broad backend or agent changes).
- [docs/eval-methodology.md](docs/eval-methodology.md): Golden Dataset format, retrieval/faithfulness metrics, and independent CI gate thresholds.

## Before Editing

1. Run `git status --short` and preserve unrelated working-tree changes.
2. Before non-trivial changes to an existing subsystem or feature, search `.agents/notes/implemented/` for the **Owning Note** to review past constraints, rationale, and rejected alternatives.
3. Use targeted searches instead of dumping the entire repository tree.

## Local Environment Baseline

- **Host OS & Shell**: Windows with PowerShell 7 (`pwsh.exe`) as the primary agent shell and Windows PowerShell 5.1 as the default Windows Terminal profile. Write verification commands as standalone lines (or guard `&&` for PowerShell 7 only) without POSIX-only shell syntax (`export`, `rm -rf`, `cat <<'EOF'`).
- **Python & `uv`**: Target Python `3.12` (`requires-python = ">=3.12,<3.13"`). Always invoke project tools via `uv run ...` rather than bare `python`, `py`, or `pip`.
- **Zero-Docker Local Mode**: Local Windows development runs with `APP_MODE=local` (embedded Qdrant path `./data/qdrant` + in-process async ingestion runner) so no local Docker daemon is required. Production (`APP_MODE=prod`) switches to Redis + ARQ worker + standalone Qdrant + Nginx on Korea Azure 2C4G.
- **Git & Line Endings**: Enforce `LF` line endings via `.gitattributes` for all code, Markdown, YAML, SQL, `Dockerfile`, and `nginx.conf` files so Linux container builds never fail on `CRLF`.

## Core Rules

- **Scope & reuse**: limit changes to the requested behavior; reuse existing helpers (`app/ingestion/chunker.py`, `app/retrieval/hybrid.py`, `app/retrieval/vector_store.py`, `app/db/session.py`, `app/eval/metrics.py`) instead of adding parallel abstractions.
- **Errors & bounds**: use structured logging (`structlog`, never bare `print()`); enforce explicit timeouts, concurrency semaphores, and retry caps on all Embedding, Rerank, OCR, and LLM API calls.
- **Boundary safety**: treat uploaded files (PDF/DOCX/MD), extracted text, LLM outputs, and user prompts as untrusted input—validate strictly with Pydantic v2 models, enforce file size caps, and never render unescaped HTML (`innerHTML`) in templates.
- **Tenant & grounding invariants**: every Qdrant search, BM25 query, and Agent tool call must enforce `kb_id` tenant isolation. Enforce grounded citations (`[1]`, `[2]`) and trigger safe refusal when top rerank score falls below the configured threshold.
- **One home per fact**: product behavior -> `README.md`; architecture & schema -> `ARCHITECTURE.md`; eval design -> `docs/eval-methodology.md`; standing AI rules -> `AGENTS.md`; design rationales & rejected alternatives -> `.agents/notes/`.
- **Agent Notes**: record or update a Simplified Chinese note in `.agents/notes/` for every non-trivial change within the same change, following [.agents/notes/README.md](.agents/notes/README.md) and [.agents/notes/implemented/AGENTS.md](.agents/notes/implemented/AGENTS.md).
- **Regression tests**: add or update targeted `pytest` tests for chunking, RRF fusion, tenant filtering, agent tools, and eval gate logic.

## Docs And Code Conventions

- Keep `AGENTS.md` in concise English; write `.agents/notes/` design notes, UI copy, and demo knowledge-base documents in Simplified Chinese.
- Never hardcode secrets, API keys, or MySQL credentials—load all configuration through `app/core/config.py` (`pydantic-settings`) from `.env`, and keep `.env.example` synchronized.
- Keep demo knowledge-base datasets brand-neutral (public national regulations + generic consumer-goods specifications; never hardcode any specific company name).

## Subsystem Constraints

- **Ingestion & Chunking (`app/ingestion/`)**: preserve `file_sha256` idempotent deduplication per `kb_id` and valid document transitions (`UPLOADED` -> `PARSING` -> `CHUNKING` -> `EMBEDDING` -> `INDEXED` / `FAILED`). Keep Parent-Child chunking structure-aware (preserve headings, page numbers, and Markdown tables intact). Support both `APP_MODE=local` and `APP_MODE=prod` (Redis + ARQ) behind `app/ingestion/queue.py`.
- **Hybrid Retrieval (`app/retrieval/`)**: combine Qdrant dense search (Bailian `text-embedding-v4`) and Chinese `jieba` BM25 lexical search via RRF fusion, followed by Bailian `gte-rerank` reranking and parent-chunk expansion. Always filter by `kb_id` (and optional `doc_type`).
- **Agent & Streaming API (`app/agent/`, `app/api/`)**: build the multi-turn agent with `pydantic-ai` using typed `AgentDeps` (`kb_id`, `session_id`) and explicit tools (`search_knowledge_base`, `compare_documents`, `audit_marketing_copy`). Persist `citations`, `tool_traces`, `ttft_ms`, `total_ms`, and `token_usage` in `chat_messages`. Stream responses via SSE.
- **Offline Eval Harness (`app/eval/`)**: compute deterministic retrieval metrics (`Recall@5`, `MRR`) and latency percentiles with `numpy`/`pandas`; evaluate `Faithfulness` and `Answer Relevance` with natural-language judge `reason`. Always enforce independent per-metric thresholds and track `min` alongside `mean`—never average unrelated metrics into one blended score.
- **Database & Migrations (`app/db/`, `alembic/`)**: target Hong Kong MySQL 8.4 LTS (`InnoDB`, `utf8mb4_0900_ai_ci`, `UTC+08:00`) via SQLAlchemy 2.0 Async (`asyncmy` + `cryptography`) and `URL.create()` from split `DB_*` env vars. Isolate environments via logical schemas (`rag_hub_dev` / `rag_hub_test` vs. `rag_hub_prod`). Never use PostgreSQL-only types or syntax.
- **Frontend & Deployment (`web/`, `deploy/`)**: use native HTML + Tailwind CSS only (no SPA bundler). Keep `deploy/nginx.conf` configured with `proxy_buffering off;` and `X-Accel-Buffering: no;` on SSE routes, and keep `deploy/docker-compose.yml` free of any local MySQL container.

## Verification

Run the narrowest check covering your change, then broader by risk (full table in [CONTRIBUTING.md](CONTRIBUTING.md)). Run each command separately if using Windows PowerShell 5.1; `&&` chaining requires PowerShell 7 (`pwsh`):

- Environment sync: `uv sync`
- Lint & format: `uv run ruff check .` and `uv run ruff format --check .`
- Type check: `uv run mypy app`
- Unit tests: `uv run pytest tests/unit -q`
- Database migrations (against `rag_hub_dev` on MySQL 8.4): `uv run alembic upgrade head`, then `uv run alembic downgrade -1` and `uv run alembic upgrade head`
- Pre-release gate (PowerShell 7): `uv run ruff check . && uv run ruff format --check . && uv run mypy app && uv run pytest -q`

Report explicitly if a relevant check cannot run; never silently skip it.
