from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from qdrant_client import QdrantClient

from app.db.models import Document, DocumentStatus, KnowledgeBase
from app.ingestion.chunker import compute_file_sha256
from app.ingestion.pipeline import process_document, save_document_bytes
from app.retrieval.reranker import BailianReranker, RerankItem, RerankOutcome
from app.retrieval.search import HybridSearchEngine
from tests.unit.conftest import FakeEmbedder


class _StaticReranker:
    def __init__(self, *, score: float = 0.88, degraded: bool = False) -> None:
        self.score = score
        self.degraded = degraded

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int = 5,
    ) -> RerankOutcome:
        if self.degraded:
            return RerankOutcome(items=[], degraded=True, elapsed_ms=2)
        items = [
            RerankItem(index=idx, score=max(self.score - idx * 0.05, 0.01))
            for idx in range(min(top_n, len(documents)))
        ]
        return RerankOutcome(items=items, degraded=False, elapsed_ms=3)


async def _seed_doc(
    session_factory: Any,
    qdrant: QdrantClient,
    embedder: FakeEmbedder,
    tmp_path: Path,
    *,
    kb_id: int,
    filename: str,
    doc_type: str,
    markdown: str,
) -> int:
    raw = markdown.encode("utf-8")
    async with session_factory() as session:
        doc = Document(
            kb_id=kb_id,
            filename=filename,
            file_sha256=compute_file_sha256(raw),
            doc_type=doc_type,
            status=DocumentStatus.UPLOADED.value,
        )
        session.add(doc)
        await session.commit()
        await session.refresh(doc)
        doc_id = doc.id

    save_document_bytes(kb_id, doc_id, filename, raw, uploads_dir=tmp_path)
    await process_document(
        doc_id,
        session_factory=session_factory,
        embedder=embedder,
        qdrant_client=qdrant,
        uploads_dir=tmp_path,
    )
    return doc_id


async def test_reranker_retries_and_parses_dashscope_response() -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"message": "temporary unavailable"})
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 1, "relevance_score": 0.91},
                        {"index": 0, "relevance_score": 0.42},
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        reranker = BailianReranker(
            api_key="fake-key",
            max_retries=2,
            http_client=http_client,
        )
        outcome = await reranker.rerank("儿童牙膏小金盾", ["文本A", "文本B"], top_n=2)

    assert calls == 2
    assert outcome.degraded is False
    assert len(outcome.items) == 2
    assert outcome.items[0].index == 1
    assert outcome.items[0].score == 0.91


async def test_reranker_degrades_gracefully_on_persistent_error() -> None:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"message": "bad gateway"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        reranker = BailianReranker(
            api_key="fake-key",
            max_retries=1,
            http_client=http_client,
        )
        outcome = await reranker.rerank("测试查询", ["候选一", "候选二"], top_n=2)

    assert outcome.degraded is True
    assert outcome.items == []


async def test_reranker_falls_back_from_v1_403_to_v2() -> None:
    seen_models: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        if '"gte-rerank-v2"' in body:
            seen_models.append("gte-rerank-v2")
            return httpx.Response(
                200,
                json={"output": {"results": [{"index": 0, "relevance_score": 0.77}]}},
            )
        seen_models.append("gte-rerank")
        return httpx.Response(403, json={"code": "AccessDenied"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        reranker = BailianReranker(
            api_key="fake-key",
            model="gte-rerank",
            max_retries=1,
            http_client=http_client,
        )
        outcome = await reranker.rerank("儿童牙膏", ["小金盾规范"], top_n=1)

    assert seen_models == ["gte-rerank", "gte-rerank-v2"]
    assert outcome.degraded is False
    assert outcome.items[0].score == 0.77


async def test_hybrid_search_enforces_tenant_isolation_and_parent_expansion(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    async with sqlite_session_factory() as session:
        kb1 = KnowledgeBase(slug="kb-tenant-1", name="租户一", description="", retrieval_config={})
        kb2 = KnowledgeBase(slug="kb-tenant-2", name="租户二", description="", retrieval_config={})
        session.add(kb1)
        session.add(kb2)
        await session.commit()
        await session.refresh(kb1)
        await session.refresh(kb2)
        kb1_id, kb2_id = kb1.id, kb2.id

    embedder = FakeEmbedder()
    doc1_id = await _seed_doc(
        sqlite_session_factory,
        memory_qdrant,
        embedder,
        tmp_path,
        kb_id=kb1_id,
        filename="reg_kb1.md",
        doc_type="regulation",
        markdown="# 儿童牙膏规范\n\n儿童含氟牙膏总氟量 0.05%-0.11%，包装须标注小金盾标志。",
    )
    await _seed_doc(
        sqlite_session_factory,
        memory_qdrant,
        embedder,
        tmp_path,
        kb_id=kb2_id,
        filename="secret_kb2.md",
        doc_type="regulation",
        markdown="# 机密条款\n\n租户二内部专用数据，儿童牙膏总氟量测试隔离。",
    )

    engine = HybridSearchEngine(
        session_factory=sqlite_session_factory,
        embedder=embedder,
        reranker=_StaticReranker(score=0.86),
        qdrant_client=memory_qdrant,
    )
    result = await engine.search(kb_id=kb1_id, query="儿童含氟牙膏 小金盾", doc_type="regulation")

    assert result.should_refuse is False
    assert result.rerank_degraded is False
    assert result.top_rerank_score == 0.86
    assert len(result.hits) == 1
    assert result.hits[0].document_id == doc1_id
    assert result.hits[0].document_name == "reg_kb1.md"
    assert result.hits[0].page_start == 1
    assert "小金盾标志" in result.hits[0].parent_content
    assert all(h.document_name != "secret_kb2.md" for h in result.hits)


async def test_hybrid_search_degradation_and_refusal_threshold(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    async with sqlite_session_factory() as session:
        kb = KnowledgeBase(slug="kb-rerank", name="精排测试库", description="", retrieval_config={})
        session.add(kb)
        await session.commit()
        await session.refresh(kb)
        kb_id = kb.id

    embedder = FakeEmbedder()
    await _seed_doc(
        sqlite_session_factory,
        memory_qdrant,
        embedder,
        tmp_path,
        kb_id=kb_id,
        filename="oral_care.md",
        doc_type="product_manual",
        markdown="# 产品说明\n\nOC-01 含硝酸钾 5% 与氟化钠，适合成人敏感人群。",
    )

    # 1. Rerank unavailable -> graceful fallback to RRF without false refusal
    degraded_engine = HybridSearchEngine(
        session_factory=sqlite_session_factory,
        embedder=embedder,
        reranker=_StaticReranker(degraded=True),
        qdrant_client=memory_qdrant,
    )
    degraded_res = await degraded_engine.search(kb_id=kb_id, query="OC-01 硝酸钾")
    assert degraded_res.rerank_degraded is True
    assert degraded_res.should_refuse is False
    assert len(degraded_res.hits) == 1
    assert degraded_res.hits[0].rerank_score is None

    # 2. Rerank returns score below threshold (0.35) -> should_refuse=True
    low_score_engine = HybridSearchEngine(
        session_factory=sqlite_session_factory,
        embedder=embedder,
        reranker=_StaticReranker(score=0.18),
        qdrant_client=memory_qdrant,
    )
    refusal_res = await low_score_engine.search(kb_id=kb_id, query="海外工厂第三季度净利润")
    assert refusal_res.rerank_degraded is False
    assert refusal_res.top_rerank_score == 0.18
    assert refusal_res.should_refuse is True
