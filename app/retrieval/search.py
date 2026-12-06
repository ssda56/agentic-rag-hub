from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass

import structlog
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.db.models import ChildChunk, Document, DocumentStatus, ParentChunk
from app.db.session import AsyncSessionLocal
from app.retrieval.embedder import BailianEmbedder, EmbedderProtocol
from app.retrieval.hybrid import reciprocal_rank_fusion, should_refuse_by_rerank, tokenize_zh
from app.retrieval.reranker import BailianReranker, RerankerProtocol
from app.retrieval.vector_store import get_qdrant_client, search_dense_points

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class SearchHit:
    rank: int
    parent_id: int
    child_id: int
    document_id: int
    document_name: str
    doc_type: str
    section_title: str
    page_start: int
    page_end: int
    parent_content: str
    child_snippet: str
    rerank_score: float | None
    rrf_score: float
    dense_score: float | None
    bm25_score: float | None


@dataclass(frozen=True)
class HybridSearchResult:
    query: str
    kb_id: int
    hits: list[SearchHit]
    top_rerank_score: float | None
    should_refuse: bool
    rerank_degraded: bool
    dense_hit_count: int
    bm25_hit_count: int
    elapsed_ms: int


def _bm25_rank_children(
    query: str,
    children: Sequence[ChildChunk],
    top_n: int,
) -> list[tuple[str, float]]:
    """Compute BM25 ranking over tenant-filtered child_chunks.bm25_tokens."""
    query_tokens = tokenize_zh(query)
    if not query_tokens or not children:
        return []

    corpus: list[list[str]] = []
    point_ids: list[str] = []
    for child in children:
        tokens = child.bm25_tokens.split() if child.bm25_tokens else tokenize_zh(child.content)
        if not tokens:
            tokens = ["_empty_"]
        corpus.append(tokens)
        point_ids.append(child.qdrant_point_id)

    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)
    scored = [
        (point_id, float(score))
        for point_id, score in zip(point_ids, scores, strict=True)
        if float(score) > 0.0
    ]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:top_n]


class HybridSearchEngine:
    """Tenant-isolated Dual-Path Retrieval (Qdrant + jieba BM25) -> RRF -> Rerank -> Parent."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        embedder: EmbedderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        qdrant_client: QdrantClient | None = None,
    ) -> None:
        self._session_factory = session_factory or AsyncSessionLocal
        self._embedder = embedder or BailianEmbedder()
        self._reranker = reranker or BailianReranker()
        self._qdrant_client = qdrant_client

    def _get_qdrant(self) -> QdrantClient:
        return self._qdrant_client or get_qdrant_client()

    async def _dense_recall(
        self,
        *,
        kb_id: int,
        query: str,
        doc_type: str | None,
        document_ids: Sequence[int] | None,
        recall_k: int,
    ) -> list[tuple[str, float]]:
        vectors = await self._embedder.embed_texts([query])
        if not vectors:
            return []
        points = await asyncio.to_thread(
            search_dense_points,
            self._get_qdrant(),
            query_vector=vectors[0],
            kb_id=kb_id,
            doc_type=doc_type,
            document_ids=document_ids,
            limit=recall_k,
        )
        return [(str(pt.id), float(pt.score)) for pt in points]

    async def _load_tenant_children(
        self,
        *,
        kb_id: int,
        doc_type: str | None,
        document_ids: Sequence[int] | None,
    ) -> list[ChildChunk]:
        stmt = (
            select(ChildChunk)
            .join(Document, Document.id == ChildChunk.document_id)
            .where(
                ChildChunk.kb_id == kb_id,
                Document.kb_id == kb_id,
                Document.status == DocumentStatus.INDEXED.value,
            )
        )
        if doc_type:
            stmt = stmt.where(Document.doc_type == doc_type)
        if document_ids:
            stmt = stmt.where(ChildChunk.document_id.in_(list(document_ids)))

        async with self._session_factory() as session:
            return list((await session.scalars(stmt)).all())

    async def search(
        self,
        *,
        kb_id: int,
        query: str,
        doc_type: str | None = None,
        document_ids: Sequence[int] | None = None,
        top_k: int = 5,
        recall_k: int = 20,
    ) -> HybridSearchResult:
        started = time.perf_counter()
        settings = get_settings()
        clean_query = query.strip()
        if not clean_query:
            return HybridSearchResult(
                query=clean_query,
                kb_id=kb_id,
                hits=[],
                top_rerank_score=None,
                should_refuse=True,
                rerank_degraded=False,
                dense_hit_count=0,
                bm25_hit_count=0,
                elapsed_ms=0,
            )

        # Parallel Path A (Qdrant dense) + Path B (MySQL tenant child_chunks for BM25)
        dense_pairs, tenant_children = await asyncio.gather(
            self._dense_recall(
                kb_id=kb_id,
                query=clean_query,
                doc_type=doc_type,
                document_ids=document_ids,
                recall_k=recall_k,
            ),
            self._load_tenant_children(
                kb_id=kb_id,
                doc_type=doc_type,
                document_ids=document_ids,
            ),
        )

        bm25_pairs = await asyncio.to_thread(
            _bm25_rank_children, clean_query, tenant_children, recall_k
        )
        child_by_point_id = {c.qdrant_point_id: c for c in tenant_children}

        # Filter dense candidates through tenant-verified child_by_point_id
        dense_scores = {pid: score for pid, score in dense_pairs if pid in child_by_point_id}
        bm25_scores = {pid: score for pid, score in bm25_pairs if pid in child_by_point_id}
        dense_ranked = [pid for pid, _ in dense_pairs if pid in child_by_point_id]
        bm25_ranked = [pid for pid, _ in bm25_pairs if pid in child_by_point_id]

        fused = reciprocal_rank_fusion(
            [dense_ranked, bm25_ranked],
            k=settings.rrf_k,
            top_n=recall_k,
        )
        if not fused:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return HybridSearchResult(
                query=clean_query,
                kb_id=kb_id,
                hits=[],
                top_rerank_score=None,
                should_refuse=True,
                rerank_degraded=False,
                dense_hit_count=len(dense_ranked),
                bm25_hit_count=len(bm25_ranked),
                elapsed_ms=elapsed_ms,
            )

        rrf_scores = dict(fused)
        candidate_children = [child_by_point_id[pid] for pid, _ in fused]

        # Rerank fused candidates; degrade gracefully to RRF on service failure
        rerank_outcome = await self._reranker.rerank(
            query=clean_query,
            documents=[c.content for c in candidate_children],
            top_n=max(top_k * 2, top_k),
        )

        selected: list[tuple[ChildChunk, float | None]] = []
        top_rerank_score: float | None = None
        if not rerank_outcome.degraded and rerank_outcome.items:
            top_rerank_score = rerank_outcome.items[0].score
            selected = [
                (candidate_children[item.index], item.score) for item in rerank_outcome.items
            ]
            should_refuse = should_refuse_by_rerank(
                top_rerank_score, threshold=settings.rerank_refusal_threshold
            )
        elif not rerank_outcome.degraded and not rerank_outcome.items:
            should_refuse = True
        else:
            # Graceful fallback to RRF order when Rerank is unavailable
            selected = [(child, None) for child in candidate_children[: max(top_k * 2, top_k)]]
            should_refuse = len(selected) == 0

        # Deduplicate by parent_id while preserving highest-ranked order
        dedup_selected: list[tuple[ChildChunk, float | None]] = []
        seen_parents: set[int] = set()
        for child, r_score in selected:
            if child.parent_id in seen_parents:
                continue
            seen_parents.add(child.parent_id)
            dedup_selected.append((child, r_score))
            if len(dedup_selected) >= top_k:
                break

        parent_ids = [child.parent_id for child, _ in dedup_selected]
        parent_doc_map: dict[int, tuple[ParentChunk, Document]] = {}
        if parent_ids:
            async with self._session_factory() as session:
                rows = (
                    await session.execute(
                        select(ParentChunk, Document)
                        .join(Document, Document.id == ParentChunk.document_id)
                        .where(
                            ParentChunk.id.in_(parent_ids),
                            ParentChunk.kb_id == kb_id,
                            Document.kb_id == kb_id,
                        )
                    )
                ).all()
                for parent, doc in rows:
                    parent_doc_map[parent.id] = (parent, doc)

        hits: list[SearchHit] = []
        for rank, (child, r_score) in enumerate(dedup_selected, start=1):
            entry = parent_doc_map.get(child.parent_id)
            if entry is None:
                continue
            parent, doc = entry
            hits.append(
                SearchHit(
                    rank=rank,
                    parent_id=parent.id,
                    child_id=child.id,
                    document_id=doc.id,
                    document_name=doc.filename,
                    doc_type=doc.doc_type,
                    section_title=parent.section_title,
                    page_start=parent.page_start,
                    page_end=parent.page_end,
                    parent_content=parent.content,
                    child_snippet=child.content,
                    rerank_score=r_score,
                    rrf_score=rrf_scores.get(child.qdrant_point_id, 0.0),
                    dense_score=dense_scores.get(child.qdrant_point_id),
                    bm25_score=bm25_scores.get(child.qdrant_point_id),
                )
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "hybrid_search_completed",
            kb_id=kb_id,
            doc_type=doc_type,
            dense_hits=len(dense_ranked),
            bm25_hits=len(bm25_ranked),
            final_hits=len(hits),
            top_rerank_score=top_rerank_score,
            should_refuse=should_refuse,
            rerank_degraded=rerank_outcome.degraded,
            elapsed_ms=elapsed_ms,
        )
        return HybridSearchResult(
            query=clean_query,
            kb_id=kb_id,
            hits=hits,
            top_rerank_score=top_rerank_score,
            should_refuse=should_refuse,
            rerank_degraded=rerank_outcome.degraded,
            dense_hit_count=len(dense_ranked),
            bm25_hit_count=len(bm25_ranked),
            elapsed_ms=elapsed_ms,
        )
