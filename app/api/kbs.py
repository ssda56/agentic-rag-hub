from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated

import structlog
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from qdrant_client import QdrantClient
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import (
    DocumentDeleteResponse,
    DocumentResponse,
    DocumentUploadResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
)
from app.db.models import Document, DocumentStatus, KnowledgeBase
from app.db.session import get_db
from app.ingestion.chunker import compute_file_sha256
from app.ingestion.pipeline import (
    DEFAULT_UPLOADS_DIR,
    MAX_UPLOAD_BYTES,
    remove_document_file,
    run_document_ingestion_safe,
    sanitize_filename,
    save_document_bytes,
)
from app.ingestion.queue import enqueue_ingestion_job
from app.retrieval.vector_store import delete_document_points, get_qdrant_client

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/kbs", tags=["knowledge-bases"])

LocalRunnerFactory = Callable[[int], Awaitable[None]]


def get_uploads_dir() -> Path:
    return DEFAULT_UPLOADS_DIR


def get_qdrant_dep() -> QdrantClient:
    return get_qdrant_client()


def get_local_ingestion_runner() -> LocalRunnerFactory:
    return run_document_ingestion_safe


async def _read_upload_bounded(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024  # 1 MB chunks
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    return data


@router.post("", response_model=KnowledgeBaseResponse, status_code=status.HTTP_201_CREATED)
async def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> KnowledgeBaseResponse:
    existing = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == payload.slug))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Knowledge base with slug '{payload.slug}' already exists",
        )
    kb = KnowledgeBase(
        slug=payload.slug,
        name=payload.name.strip(),
        description=payload.description.strip(),
        retrieval_config=payload.retrieval_config,
    )
    db.add(kb)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Knowledge base with slug '{payload.slug}' already exists",
        ) from exc
    await db.refresh(kb)
    return KnowledgeBaseResponse(
        id=kb.id,
        slug=kb.slug,
        name=kb.name,
        description=kb.description,
        retrieval_config=kb.retrieval_config,
        document_count=0,
        created_at=kb.created_at,
        updated_at=kb.updated_at,
    )


@router.get("", response_model=list[KnowledgeBaseResponse])
async def list_knowledge_bases(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[KnowledgeBaseResponse]:
    stmt = (
        select(KnowledgeBase, func.count(Document.id).label("doc_count"))
        .outerjoin(Document, Document.kb_id == KnowledgeBase.id)
        .group_by(KnowledgeBase.id)
        .order_by(KnowledgeBase.id.asc())
    )
    rows = (await db.execute(stmt)).all()
    return [
        KnowledgeBaseResponse(
            id=kb.id,
            slug=kb.slug,
            name=kb.name,
            description=kb.description,
            retrieval_config=kb.retrieval_config,
            document_count=int(doc_count),
            created_at=kb.created_at,
            updated_at=kb.updated_at,
        )
        for kb, doc_count in rows
    ]


@router.post(
    "/{kb_id}/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    kb_id: int,
    background_tasks: BackgroundTasks,
    response: Response,
    file: Annotated[UploadFile, File(...)],
    db: Annotated[AsyncSession, Depends(get_db)],
    uploads_dir: Annotated[Path, Depends(get_uploads_dir)],
    local_runner: Annotated[LocalRunnerFactory, Depends(get_local_ingestion_runner)],
    doc_type: Annotated[str, Form()] = "general",
) -> DocumentUploadResponse:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )

    raw_filename = file.filename or ""
    try:
        safe_filename = sanitize_filename(raw_filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    clean_doc_type = (doc_type.strip() or "general")[:32]
    data = await _read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
    file_sha256 = compute_file_sha256(data)

    existing = await db.scalar(
        select(Document).where(Document.kb_id == kb_id, Document.file_sha256 == file_sha256)
    )
    if existing is not None:
        response.status_code = status.HTTP_200_OK
        logger.info(
            "document_upload_deduplicated",
            kb_id=kb_id,
            document_id=existing.id,
            file_sha256=file_sha256,
        )
        return DocumentUploadResponse(
            document_id=existing.id,
            kb_id=kb_id,
            filename=existing.filename,
            file_sha256=existing.file_sha256,
            doc_type=existing.doc_type,
            status=existing.status,
            deduplicated=True,
            job_id=None,
        )

    doc = Document(
        kb_id=kb_id,
        filename=safe_filename[:255],
        file_sha256=file_sha256,
        doc_type=clean_doc_type,
        status=DocumentStatus.UPLOADED.value,
    )
    db.add(doc)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        existing_race = await db.scalar(
            select(Document).where(Document.kb_id == kb_id, Document.file_sha256 == file_sha256)
        )
        if existing_race is not None:
            response.status_code = status.HTTP_200_OK
            return DocumentUploadResponse(
                document_id=existing_race.id,
                kb_id=kb_id,
                filename=existing_race.filename,
                file_sha256=existing_race.file_sha256,
                doc_type=existing_race.doc_type,
                status=existing_race.status,
                deduplicated=True,
                job_id=None,
            )
        raise

    await db.refresh(doc)
    await asyncio.to_thread(
        save_document_bytes, kb_id, doc.id, doc.filename, data, uploads_dir=uploads_dir
    )

    async def _schedule_local(doc_id: int) -> None:
        background_tasks.add_task(local_runner, doc_id)

    job_id = await enqueue_ingestion_job(doc.id, local_runner=_schedule_local)
    logger.info(
        "document_upload_queued",
        kb_id=kb_id,
        document_id=doc.id,
        job_id=job_id,
        filename=doc.filename,
        size_bytes=len(data),
    )
    return DocumentUploadResponse(
        document_id=doc.id,
        kb_id=kb_id,
        filename=doc.filename,
        file_sha256=doc.file_sha256,
        doc_type=doc.doc_type,
        status=doc.status,
        deduplicated=False,
        job_id=job_id,
    )


@router.get("/{kb_id}/documents", response_model=list[DocumentResponse])
async def list_documents(
    kb_id: int,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[DocumentResponse]:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )
    docs = (
        await db.scalars(
            select(Document).where(Document.kb_id == kb_id).order_by(Document.id.desc())
        )
    ).all()
    return [DocumentResponse.model_validate(doc) for doc in docs]


@router.delete("/{kb_id}/documents/{doc_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    kb_id: int,
    doc_id: int,
    db: Annotated[AsyncSession, Depends(get_db)],
    qdrant: Annotated[QdrantClient, Depends(get_qdrant_dep)],
    uploads_dir: Annotated[Path, Depends(get_uploads_dir)],
) -> DocumentDeleteResponse:
    doc = await db.scalar(select(Document).where(Document.id == doc_id, Document.kb_id == kb_id))
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id} not found in knowledge base {kb_id}",
        )

    filename = doc.filename
    await asyncio.to_thread(delete_document_points, qdrant, kb_id, doc_id)
    await db.delete(doc)
    await db.commit()
    await asyncio.to_thread(remove_document_file, kb_id, doc_id, filename, uploads_dir=uploads_dir)
    logger.info("document_deleted", kb_id=kb_id, document_id=doc_id)
    return DocumentDeleteResponse(deleted=True, kb_id=kb_id, document_id=doc_id)
