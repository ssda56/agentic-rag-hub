from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from qdrant_client import QdrantClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.logging import configure_logging
from app.db.models import (
    ChildChunk,
    Document,
    DocumentStatus,
    EvalCase,
    KnowledgeBase,
    ParentChunk,
)
from app.db.session import AsyncSessionLocal, engine
from app.eval.runner import SUPPORTED_STRATEGIES, EvalRunner, StrategyName
from app.ingestion.chunker import compute_file_sha256
from app.ingestion.pipeline import DEFAULT_UPLOADS_DIR, process_document, save_document_bytes
from app.retrieval.embedder import BailianEmbedder, EmbedderProtocol
from app.retrieval.vector_store import (
    close_qdrant_clients,
    count_collection_points,
    get_qdrant_client,
)

logger = structlog.get_logger(__name__)

DEMO_KB_SLUG = "oral-care-compliance-demo"
DEMO_KB_NAME = "口腔护理合规与产品演示库"
DEMO_KB_DESC = "公开国家口腔护理监管要点与脱敏通用口腔护理 SKU 手册演示知识库。"
DEMO_DOCS_SPEC: tuple[tuple[str, str], ...] = (
    ("toothpaste_regulation_excerpt.md", "regulation"),
    ("generic_oral_care_skus.md", "product_manual"),
)
DEMO_EVAL_FILE = "golden_eval_sample.jsonl"
DEMO_DATASET_VERSION = "v1"


@dataclass(frozen=True)
class SeedDemoReport:
    kb_id: int
    kb_slug: str
    documents_total: int
    documents_indexed_now: int
    documents_skipped_existing: int
    parent_chunks_total: int
    child_chunks_total: int
    qdrant_points_total: int
    eval_cases_total: int
    eval_cases_inserted_now: int
    elapsed_ms: int


async def seed_demo(
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    embedder: EmbedderProtocol | None = None,
    qdrant_client: QdrantClient | None = None,
    demo_docs_dir: Path = Path("data/demo_docs"),
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
) -> SeedDemoReport:
    """Idempotently seed demo KB, ingest demo Markdown docs, and load golden eval cases."""
    started = time.perf_counter()
    active_session_factory = session_factory or AsyncSessionLocal
    active_embedder = embedder or BailianEmbedder()
    active_qdrant = qdrant_client or get_qdrant_client()

    docs_indexed_now = 0
    docs_skipped_existing = 0
    eval_inserted_now = 0

    async with active_session_factory() as session:
        kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == DEMO_KB_SLUG))
        if kb is None:
            kb = KnowledgeBase(
                slug=DEMO_KB_SLUG,
                name=DEMO_KB_NAME,
                description=DEMO_KB_DESC,
                retrieval_config={"top_k": 5, "hybrid": True},
            )
            session.add(kb)
            await session.commit()
            await session.refresh(kb)
            logger.info("demo_kb_created", kb_id=kb.id, slug=kb.slug)
        else:
            logger.info("demo_kb_reused", kb_id=kb.id, slug=kb.slug)
        kb_id = kb.id

    # Ingest demo documents idempotently
    for filename, doc_type in DEMO_DOCS_SPEC:
        src_path = demo_docs_dir / filename
        if not src_path.exists():
            raise FileNotFoundError(f"Demo document missing: {src_path}")
        raw_bytes = await asyncio.to_thread(src_path.read_bytes)
        file_sha256 = compute_file_sha256(raw_bytes)

        async with active_session_factory() as session:
            existing = await session.scalar(
                select(Document).where(Document.kb_id == kb_id, Document.file_sha256 == file_sha256)
            )
            if existing is None:
                doc = Document(
                    kb_id=kb_id,
                    filename=filename,
                    file_sha256=file_sha256,
                    doc_type=doc_type,
                    status=DocumentStatus.UPLOADED.value,
                )
                session.add(doc)
                await session.commit()
                await session.refresh(doc)
                doc_id = doc.id
                needs_processing = True
            else:
                doc_id = existing.id
                existing_points = await asyncio.to_thread(
                    count_collection_points,
                    active_qdrant,
                    kb_id=kb_id,
                    document_id=doc_id,
                )
                needs_processing = (
                    existing.status != DocumentStatus.INDEXED.value or existing_points == 0
                )

        if needs_processing:
            await asyncio.to_thread(
                save_document_bytes, kb_id, doc_id, filename, raw_bytes, uploads_dir=uploads_dir
            )
            await process_document(
                doc_id,
                session_factory=active_session_factory,
                embedder=active_embedder,
                qdrant_client=active_qdrant,
                uploads_dir=uploads_dir,
            )
            docs_indexed_now += 1
        else:
            docs_skipped_existing += 1

    # Load golden eval cases idempotently
    eval_path = demo_docs_dir / DEMO_EVAL_FILE
    if not eval_path.exists():
        raise FileNotFoundError(f"Demo eval file missing: {eval_path}")
    eval_lines = [
        line.strip()
        for line in (await asyncio.to_thread(eval_path.read_text, encoding="utf-8")).splitlines()
        if line.strip()
    ]

    async with active_session_factory() as session:
        existing_questions = set(
            (
                await session.scalars(
                    select(EvalCase.question).where(
                        EvalCase.kb_id == kb_id,
                        EvalCase.dataset_version == DEMO_DATASET_VERSION,
                    )
                )
            ).all()
        )
        for line in eval_lines:
            item: dict[str, Any] = json.loads(line)
            question = str(item["question"]).strip()
            if question in existing_questions:
                continue
            session.add(
                EvalCase(
                    kb_id=kb_id,
                    dataset_version=DEMO_DATASET_VERSION,
                    question=question,
                    expected_answer=str(item["expected_answer"]).strip(),
                    expected_doc_ids=list(item.get("expected_docs", [])),
                    should_refuse=bool(item.get("should_refuse", False)),
                )
            )
            existing_questions.add(question)
            eval_inserted_now += 1
        await session.commit()

        documents_total = int(
            await session.scalar(select(func.count(Document.id)).where(Document.kb_id == kb_id))
            or 0
        )
        parent_chunks_total = int(
            await session.scalar(
                select(func.count(ParentChunk.id)).where(ParentChunk.kb_id == kb_id)
            )
            or 0
        )
        child_chunks_total = int(
            await session.scalar(select(func.count(ChildChunk.id)).where(ChildChunk.kb_id == kb_id))
            or 0
        )
        eval_cases_total = int(
            await session.scalar(select(func.count(EvalCase.id)).where(EvalCase.kb_id == kb_id))
            or 0
        )

    qdrant_points_total = await asyncio.to_thread(
        count_collection_points, active_qdrant, kb_id=kb_id
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    report = SeedDemoReport(
        kb_id=kb_id,
        kb_slug=DEMO_KB_SLUG,
        documents_total=documents_total,
        documents_indexed_now=docs_indexed_now,
        documents_skipped_existing=docs_skipped_existing,
        parent_chunks_total=parent_chunks_total,
        child_chunks_total=child_chunks_total,
        qdrant_points_total=qdrant_points_total,
        eval_cases_total=eval_cases_total,
        eval_cases_inserted_now=eval_inserted_now,
        elapsed_ms=elapsed_ms,
    )
    logger.info(
        "seed_demo_completed",
        kb_id=report.kb_id,
        kb_slug=report.kb_slug,
        documents_total=report.documents_total,
        documents_indexed_now=report.documents_indexed_now,
        documents_skipped_existing=report.documents_skipped_existing,
        parent_chunks_total=report.parent_chunks_total,
        child_chunks_total=report.child_chunks_total,
        qdrant_points_total=report.qdrant_points_total,
        eval_cases_total=report.eval_cases_total,
        eval_cases_inserted_now=report.eval_cases_inserted_now,
        elapsed_ms=report.elapsed_ms,
    )
    return report


async def _run_seed_demo_cli() -> int:
    configure_logging()
    try:
        await seed_demo()
        return 0
    finally:
        close_qdrant_clients()
        await engine.dispose()


async def _run_eval_cli(
    kb_id: int,
    strategy: StrategyName,
    dataset_version: str,
) -> int:
    configure_logging()
    try:
        runner = EvalRunner()
        run_row = await runner.run(
            kb_id=kb_id,
            strategy_name=strategy,
            dataset_version=dataset_version,
        )
        logger.info(
            "cli_run_eval_finished",
            run_id=run_row.id,
            kb_id=run_row.kb_id,
            strategy=run_row.strategy_name,
            gate_passed=run_row.gate_passed,
            metrics=run_row.metrics_summary.get("metrics"),
            checks=run_row.metrics_summary.get("checks"),
        )
        return 0
    finally:
        close_qdrant_clients()
        await engine.dispose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Agentic RAG Hub operational CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "seed-demo",
        help="Idempotently seed the demo knowledge base, documents, embeddings, and eval cases.",
    )
    eval_parser = subparsers.add_parser(
        "run-eval",
        help="Run offline A/B RAG evaluation on a knowledge base and persist metrics to eval_runs.",
    )
    eval_parser.add_argument("--kb-id", type=int, required=True, help="Target knowledge base ID.")
    eval_parser.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=list(SUPPORTED_STRATEGIES),
        help="Retrieval strategy to evaluate.",
    )
    eval_parser.add_argument(
        "--dataset-version",
        type=str,
        default="v1",
        help="Eval dataset version (default: v1).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "seed-demo":
        return asyncio.run(_run_seed_demo_cli())
    if args.command == "run-eval":
        return asyncio.run(
            _run_eval_cli(
                kb_id=args.kb_id,
                strategy=args.strategy,
                dataset_version=args.dataset_version,
            )
        )
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
