from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import select

from app.api import kbs as kbs_api
from app.cli import seed_demo
from app.core.config import get_settings
from app.db.models import ChildChunk, Document, DocumentStatus, KnowledgeBase, ParentChunk
from app.db.session import get_db
from app.ingestion.chunker import compute_file_sha256
from app.ingestion.pipeline import (
    MAX_UPLOAD_BYTES,
    process_document,
    run_document_ingestion_safe,
    save_document_bytes,
)
from app.main import app
from app.retrieval.vector_store import build_tenant_filter, count_collection_points
from tests.unit.conftest import FakeEmbedder


async def _create_kb(session_factory: Any, slug: str, name: str) -> int:
    async with session_factory() as session:
        kb = KnowledgeBase(slug=slug, name=name, description="", retrieval_config={})
        session.add(kb)
        await session.commit()
        await session.refresh(kb)
        return kb.id


async def test_process_document_state_machine_and_dual_index(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    kb_id = await _create_kb(sqlite_session_factory, "kb-alpha", "合规库A")
    md_bytes = (
        "# 第一章 总则\n\n"
        + ("牙膏实行备案管理，功效宣称应当有充分的科学依据。" * 15)
        + "\n\n## 第二章 儿童牙膏\n\n儿童牙膏须标注小金盾，总氟量 0.05%-0.11%。"
    ).encode()

    async with sqlite_session_factory() as session:
        doc = Document(
            kb_id=kb_id,
            filename="reg.md",
            file_sha256=compute_file_sha256(md_bytes),
            doc_type="regulation",
            status=DocumentStatus.UPLOADED.value,
        )
        session.add(doc)
        await session.commit()
        await session.refresh(doc)
        doc_id = doc.id

    save_document_bytes(kb_id, doc_id, "reg.md", md_bytes, uploads_dir=tmp_path)
    transitions: list[str] = []
    embedder = FakeEmbedder()

    result = await process_document(
        doc_id,
        session_factory=sqlite_session_factory,
        embedder=embedder,
        qdrant_client=memory_qdrant,
        uploads_dir=tmp_path,
        on_status_change=transitions.append,
    )

    assert transitions == [
        DocumentStatus.PARSING.value,
        DocumentStatus.CHUNKING.value,
        DocumentStatus.EMBEDDING.value,
        DocumentStatus.INDEXED.value,
    ]
    assert result.status == DocumentStatus.INDEXED.value
    assert result.parent_chunk_count >= 2
    assert result.child_chunk_count >= result.parent_chunk_count

    async with sqlite_session_factory() as session:
        refreshed = await session.scalar(select(Document).where(Document.id == doc_id))
        assert refreshed is not None
        assert refreshed.status == DocumentStatus.INDEXED.value
        assert refreshed.error_message is None

        parents = (
            await session.scalars(select(ParentChunk).where(ParentChunk.document_id == doc_id))
        ).all()
        children = (
            await session.scalars(select(ChildChunk).where(ChildChunk.document_id == doc_id))
        ).all()
        assert len(parents) == result.parent_chunk_count
        assert len(children) == result.child_chunk_count
        assert all(c.bm25_tokens.strip() for c in children)

    # Verify Qdrant points and payload fields
    assert count_collection_points(memory_qdrant, kb_id=kb_id) == result.child_chunk_count
    points, _ = memory_qdrant.scroll(
        collection_name=get_settings().qdrant_collection,
        scroll_filter=build_tenant_filter(kb_id=kb_id, doc_type="regulation"),
        with_payload=True,
        limit=100,
    )
    assert len(points) == result.child_chunk_count
    sample_payload = points[0].payload or {}
    for key in ("kb_id", "document_id", "parent_id", "doc_type", "page_no", "section_title"):
        assert key in sample_payload
    assert sample_payload["kb_id"] == kb_id
    assert sample_payload["document_id"] == doc_id
    assert sample_payload["doc_type"] == "regulation"


async def test_process_document_records_failed_status_on_embedder_error(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    kb_id = await _create_kb(sqlite_session_factory, "kb-fail", "异常测试库")
    md_bytes = "# 标题\n\n测试嵌入异常时的状态回滚。".encode()

    async with sqlite_session_factory() as session:
        doc = Document(
            kb_id=kb_id,
            filename="fail.md",
            file_sha256=compute_file_sha256(md_bytes),
            doc_type="general",
            status=DocumentStatus.UPLOADED.value,
        )
        session.add(doc)
        await session.commit()
        await session.refresh(doc)
        doc_id = doc.id

    save_document_bytes(kb_id, doc_id, "fail.md", md_bytes, uploads_dir=tmp_path)
    transitions: list[str] = []
    failing_embedder = FakeEmbedder(fail_with=RuntimeError("Bailian API 503"))

    with pytest.raises(RuntimeError, match="Bailian API 503"):
        await process_document(
            doc_id,
            session_factory=sqlite_session_factory,
            embedder=failing_embedder,
            qdrant_client=memory_qdrant,
            uploads_dir=tmp_path,
            on_status_change=transitions.append,
        )

    assert transitions == [
        DocumentStatus.PARSING.value,
        DocumentStatus.CHUNKING.value,
        DocumentStatus.EMBEDDING.value,
        DocumentStatus.FAILED.value,
    ]
    async with sqlite_session_factory() as session:
        failed_doc = await session.scalar(select(Document).where(Document.id == doc_id))
        assert failed_doc is not None
        assert failed_doc.status == DocumentStatus.FAILED.value
        assert failed_doc.error_message is not None
        assert "Bailian API 503" in failed_doc.error_message


def test_api_kb_document_upload_dedup_tenant_isolation_and_delete(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    embedder = FakeEmbedder()

    async def _override_get_db() -> AsyncIterator[Any]:
        async with sqlite_session_factory() as session:
            yield session

    async def _override_local_runner(doc_id: int) -> None:
        await run_document_ingestion_safe(
            doc_id,
            session_factory=sqlite_session_factory,
            embedder=embedder,
            qdrant_client=memory_qdrant,
            uploads_dir=tmp_path,
        )

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[kbs_api.get_qdrant_dep] = lambda: memory_qdrant
    app.dependency_overrides[kbs_api.get_uploads_dir] = lambda: tmp_path
    app.dependency_overrides[kbs_api.get_local_ingestion_runner] = lambda: _override_local_runner

    try:
        with TestClient(app) as client:
            # Create two KBs to test tenant isolation
            res1 = client.post("/api/kbs", json={"slug": "kb-one", "name": "知识库一"})
            assert res1.status_code == 201
            kb1_id = res1.json()["id"]

            res2 = client.post("/api/kbs", json={"slug": "kb-two", "name": "知识库二"})
            assert res2.status_code == 201
            kb2_id = res2.json()["id"]

            # Duplicate slug rejected
            dup_kb = client.post("/api/kbs", json={"slug": "kb-one", "name": "重复库"})
            assert dup_kb.status_code == 409

            # Upload markdown doc to KB 1
            content = "# 口腔合规\n\n儿童牙膏须标注小金盾。".encode()
            up1 = client.post(
                f"/api/kbs/{kb1_id}/documents",
                files={"file": ("doc1.md", content, "text/markdown")},
                data={"doc_type": "regulation"},
            )
            assert up1.status_code == 202
            body1 = up1.json()
            assert body1["deduplicated"] is False
            assert body1["job_id"] == f"local-job-{body1['document_id']}"
            doc1_id = body1["document_id"]

            # Upload identical bytes to KB 1 -> SHA-256 instant deduplication
            up_dup = client.post(
                f"/api/kbs/{kb1_id}/documents",
                files={"file": ("doc1_copy.md", content, "text/markdown")},
                data={"doc_type": "regulation"},
            )
            assert up_dup.status_code == 200
            assert up_dup.json()["deduplicated"] is True
            assert up_dup.json()["document_id"] == doc1_id
            assert up_dup.json()["job_id"] is None

            # Upload identical bytes to KB 2 -> allowed across different tenants
            up2 = client.post(
                f"/api/kbs/{kb2_id}/documents",
                files={"file": ("doc2.md", content, "text/markdown")},
                data={"doc_type": "product_manual"},
            )
            assert up2.status_code == 202
            doc2_id = up2.json()["document_id"]
            assert doc2_id != doc1_id

            # Verify tenant isolation in Qdrant counts
            kb1_points = count_collection_points(memory_qdrant, kb_id=kb1_id)
            kb2_points = count_collection_points(memory_qdrant, kb_id=kb2_id)
            assert kb1_points > 0
            assert kb2_points > 0

            # Verify GET /api/kbs returns document counts
            kb_list = client.get("/api/kbs").json()
            assert len(kb_list) == 2
            assert kb_list[0]["document_count"] == 1

            # Verify GET /api/kbs/{kb_id}/documents reflects INDEXED
            docs_kb1 = client.get(f"/api/kbs/{kb1_id}/documents").json()
            assert len(docs_kb1) == 1
            assert docs_kb1[0]["status"] == DocumentStatus.INDEXED.value

            # Cross-KB delete must return 404 and NOT touch KB 1's vectors
            wrong_del = client.delete(f"/api/kbs/{kb2_id}/documents/{doc1_id}")
            assert wrong_del.status_code == 404
            assert count_collection_points(memory_qdrant, kb_id=kb1_id) == kb1_points

            # Delete doc1 from KB 1 -> cleans MySQL & Qdrant without touching KB 2
            ok_del = client.delete(f"/api/kbs/{kb1_id}/documents/{doc1_id}")
            assert ok_del.status_code == 200
            assert ok_del.json()["deleted"] is True
            assert client.get(f"/api/kbs/{kb1_id}/documents").json() == []
            assert count_collection_points(memory_qdrant, kb_id=kb1_id) == 0
            assert count_collection_points(memory_qdrant, kb_id=kb2_id) == kb2_points

            # Oversized upload (> 20MB) must fail with 413
            oversized = b"a" * (MAX_UPLOAD_BYTES + 1)
            too_large = client.post(
                f"/api/kbs/{kb1_id}/documents",
                files={"file": ("huge.md", oversized, "text/markdown")},
            )
            assert too_large.status_code == 413
    finally:
        app.dependency_overrides.clear()


async def test_seed_demo_is_idempotent(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    embedder = FakeEmbedder()
    report1 = await seed_demo(
        session_factory=sqlite_session_factory,
        embedder=embedder,
        qdrant_client=memory_qdrant,
        demo_docs_dir=Path("data/demo_docs"),
        uploads_dir=tmp_path,
    )
    assert report1.documents_total == 2
    assert report1.documents_indexed_now == 2
    assert report1.documents_skipped_existing == 0
    assert report1.parent_chunks_total >= 2
    assert report1.child_chunks_total >= report1.parent_chunks_total
    assert report1.qdrant_points_total == report1.child_chunks_total
    assert report1.eval_cases_total == 23
    assert report1.eval_cases_inserted_now == 23

    # Re-run seed_demo -> must skip already indexed docs and existing eval cases
    report2 = await seed_demo(
        session_factory=sqlite_session_factory,
        embedder=embedder,
        qdrant_client=memory_qdrant,
        demo_docs_dir=Path("data/demo_docs"),
        uploads_dir=tmp_path,
    )
    assert report2.kb_id == report1.kb_id
    assert report2.documents_total == 2
    assert report2.documents_indexed_now == 0
    assert report2.documents_skipped_existing == 2
    assert report2.qdrant_points_total == report1.qdrant_points_total
    assert report2.eval_cases_total == 23
    assert report2.eval_cases_inserted_now == 0
