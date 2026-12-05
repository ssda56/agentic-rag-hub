from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import structlog
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import ChildChunk, Document, DocumentStatus, ParentChunk
from app.db.session import AsyncSessionLocal
from app.ingestion.chunker import estimate_token_count, split_pages_parent_child
from app.ingestion.parser import SUPPORTED_EXTENSIONS, OcrFunc, parse_document
from app.retrieval.embedder import BailianEmbedder, EmbedderProtocol
from app.retrieval.hybrid import tokenize_zh
from app.retrieval.vector_store import (
    delete_document_points,
    get_qdrant_client,
    upsert_child_points,
)

logger = structlog.get_logger(__name__)

DEFAULT_UPLOADS_DIR = Path("data/uploads")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

ALLOWED_STATUS_TRANSITIONS: dict[str, set[str]] = {
    DocumentStatus.UPLOADED.value: {DocumentStatus.PARSING.value, DocumentStatus.FAILED.value},
    DocumentStatus.FAILED.value: {DocumentStatus.PARSING.value, DocumentStatus.FAILED.value},
    DocumentStatus.PARSING.value: {DocumentStatus.CHUNKING.value, DocumentStatus.FAILED.value},
    DocumentStatus.CHUNKING.value: {DocumentStatus.EMBEDDING.value, DocumentStatus.FAILED.value},
    DocumentStatus.EMBEDDING.value: {DocumentStatus.INDEXED.value, DocumentStatus.FAILED.value},
    DocumentStatus.INDEXED.value: {DocumentStatus.PARSING.value, DocumentStatus.FAILED.value},
}


@dataclass(frozen=True)
class IngestionResult:
    document_id: int
    kb_id: int
    status: str
    page_count: int
    parent_chunk_count: int
    child_chunk_count: int
    elapsed_ms: int


def sanitize_filename(filename: str) -> str:
    safe_name = Path(filename).name.strip()
    if not safe_name:
        raise ValueError("Filename must not be empty")
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext or '<none>'}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return safe_name


def get_document_file_path(
    kb_id: int,
    document_id: int,
    filename: str,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
) -> Path:
    ext = Path(filename).suffix.lower()
    return uploads_dir / f"kb_{kb_id}" / f"{document_id}{ext}"


def save_document_bytes(
    kb_id: int,
    document_id: int,
    filename: str,
    data: bytes,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
) -> Path:
    path = get_document_file_path(kb_id, document_id, filename, uploads_dir=uploads_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def remove_document_file(
    kb_id: int,
    document_id: int,
    filename: str,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
) -> None:
    path = get_document_file_path(kb_id, document_id, filename, uploads_dir=uploads_dir)
    if path.exists():
        path.unlink()


def _transition_status(
    doc: Document,
    new_status: DocumentStatus,
    on_status_change: Callable[[str], None] | None = None,
) -> None:
    allowed = ALLOWED_STATUS_TRANSITIONS.get(doc.status, set())
    if new_status.value not in allowed:
        raise RuntimeError(
            f"Invalid document status transition: {doc.status} -> {new_status.value}"
        )
    doc.status = new_status.value
    if new_status != DocumentStatus.FAILED:
        doc.error_message = None
    if on_status_change is not None:
        on_status_change(new_status.value)


async def process_document(
    document_id: int,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    embedder: EmbedderProtocol | None = None,
    qdrant_client: QdrantClient | None = None,
    ocr_fn: OcrFunc | None = None,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
    on_status_change: Callable[[str], None] | None = None,
) -> IngestionResult:
    """Run ingestion state machine: UPLOADED -> PARSING -> CHUNKING -> EMBEDDING -> INDEXED."""
    started = time.perf_counter()
    active_session_factory = session_factory or AsyncSessionLocal
    active_embedder = embedder or BailianEmbedder()
    active_qdrant = qdrant_client or get_qdrant_client()

    kb_id = 0
    stage = DocumentStatus.UPLOADED.value

    async with active_session_factory() as session:
        doc = await session.scalar(select(Document).where(Document.id == document_id))
        if doc is None:
            raise ValueError(f"Document {document_id} not found")
        kb_id = doc.kb_id

        try:
            # 1. PARSING
            _transition_status(doc, DocumentStatus.PARSING, on_status_change)
            stage = DocumentStatus.PARSING.value
            await session.commit()

            file_path = get_document_file_path(
                doc.kb_id, doc.id, doc.filename, uploads_dir=uploads_dir
            )
            if not file_path.exists():
                raise FileNotFoundError(f"Uploaded file not found for document {doc.id}")
            raw_bytes = await asyncio.to_thread(file_path.read_bytes)

            parsed = await parse_document(raw_bytes, doc.filename, ocr_fn=ocr_fn)
            doc.page_count = parsed.page_count

            # 2. CHUNKING
            _transition_status(doc, DocumentStatus.CHUNKING, on_status_change)
            stage = DocumentStatus.CHUNKING.value
            await session.commit()

            bundles = split_pages_parent_child([(p.page_no, p.markdown) for p in parsed.pages])
            if not bundles:
                raise ValueError("Document produced no indexable text chunks")

            # Clear stale chunks/vectors if re-processing a previously failed or retried document
            await session.execute(delete(ChildChunk).where(ChildChunk.document_id == doc.id))
            await session.execute(delete(ParentChunk).where(ParentChunk.document_id == doc.id))
            await asyncio.to_thread(delete_document_points, active_qdrant, doc.kb_id, doc.id)

            parent_rows: list[ParentChunk] = []
            for idx, bundle in enumerate(bundles):
                parent = ParentChunk(
                    kb_id=doc.kb_id,
                    document_id=doc.id,
                    chunk_index=idx,
                    section_title=bundle.section_title[:255],
                    page_start=bundle.page_start,
                    page_end=bundle.page_end,
                    content=bundle.parent_text,
                    token_count=estimate_token_count(bundle.parent_text),
                )
                session.add(parent)
                parent_rows.append(parent)
            await session.flush()

            child_rows: list[ChildChunk] = []
            parent_meta: dict[int, tuple[int, str]] = {}
            for parent, bundle in zip(parent_rows, bundles, strict=True):
                parent_meta[parent.id] = (parent.page_start, parent.section_title)
                for child_text in bundle.child_texts:
                    tokens = " ".join(tokenize_zh(child_text))
                    child = ChildChunk(
                        kb_id=doc.kb_id,
                        document_id=doc.id,
                        parent_id=parent.id,
                        qdrant_point_id=str(uuid.uuid4()),
                        content=child_text,
                        bm25_tokens=tokens,
                        token_count=estimate_token_count(child_text),
                    )
                    session.add(child)
                    child_rows.append(child)
            await session.flush()

            # 3. EMBEDDING
            _transition_status(doc, DocumentStatus.EMBEDDING, on_status_change)
            stage = DocumentStatus.EMBEDDING.value
            await session.commit()

            vectors = await active_embedder.embed_texts([c.content for c in child_rows])
            points = [
                PointStruct(
                    id=child.qdrant_point_id,
                    vector=vector,
                    payload={
                        "kb_id": doc.kb_id,
                        "document_id": doc.id,
                        "parent_id": child.parent_id,
                        "child_id": child.id,
                        "doc_type": doc.doc_type,
                        "page_no": parent_meta[child.parent_id][0],
                        "section_title": parent_meta[child.parent_id][1],
                    },
                )
                for child, vector in zip(child_rows, vectors, strict=True)
            ]
            await asyncio.to_thread(upsert_child_points, active_qdrant, points)

            # 4. INDEXED
            _transition_status(doc, DocumentStatus.INDEXED, on_status_change)
            stage = DocumentStatus.INDEXED.value
            await session.commit()

            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                "document_ingestion_succeeded",
                document_id=doc.id,
                kb_id=doc.kb_id,
                page_count=doc.page_count,
                parent_chunks=len(parent_rows),
                child_chunks=len(child_rows),
                elapsed_ms=elapsed_ms,
            )
            return IngestionResult(
                document_id=doc.id,
                kb_id=doc.kb_id,
                status=doc.status,
                page_count=doc.page_count,
                parent_chunk_count=len(parent_rows),
                child_chunk_count=len(child_rows),
                elapsed_ms=elapsed_ms,
            )
        except Exception as exc:
            await session.rollback()
            failed_doc = await session.scalar(select(Document).where(Document.id == document_id))
            if failed_doc is not None:
                failed_doc.status = DocumentStatus.FAILED.value
                failed_doc.error_message = str(exc)[:2000]
                await session.commit()
                if on_status_change is not None:
                    on_status_change(DocumentStatus.FAILED.value)
            logger.error(
                "document_ingestion_failed",
                document_id=document_id,
                kb_id=kb_id,
                stage=stage,
                error=str(exc),
            )
            raise


async def run_document_ingestion_safe(
    document_id: int,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    embedder: EmbedderProtocol | None = None,
    qdrant_client: QdrantClient | None = None,
    ocr_fn: OcrFunc | None = None,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
) -> None:
    """Background-safe wrapper for FastAPI BackgroundTasks in local mode."""
    try:
        await process_document(
            document_id,
            session_factory=session_factory,
            embedder=embedder,
            qdrant_client=qdrant_client,
            ocr_fn=ocr_fn,
            uploads_dir=uploads_dir,
        )
    except Exception:
        # Already persisted as FAILED and logged inside process_document.
        return
