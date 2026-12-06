from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

from app.core.config import get_settings

_QDRANT_CLIENT_CACHE: dict[tuple[str, str], QdrantClient] = {}


def create_qdrant_client() -> QdrantClient:
    """Return embedded Qdrant in local mode or HTTP Qdrant in prod mode."""
    settings = get_settings()
    if settings.app_mode == "local":
        Path(settings.qdrant_local_path).mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=settings.qdrant_local_path)
    return QdrantClient(url=settings.qdrant_url)


def get_qdrant_client() -> QdrantClient:
    """Return a cached Qdrant client so local embedded mode avoids file-lock conflicts."""
    settings = get_settings()
    target = settings.qdrant_local_path if settings.app_mode == "local" else settings.qdrant_url
    key = (settings.app_mode, target)
    client = _QDRANT_CLIENT_CACHE.get(key)
    if client is None:
        client = create_qdrant_client()
        _QDRANT_CLIENT_CACHE[key] = client
    return client


def close_qdrant_clients() -> None:
    """Close and clear cached Qdrant clients cleanly on shutdown."""
    for client in list(_QDRANT_CLIENT_CACHE.values()):
        client.close()
    _QDRANT_CLIENT_CACHE.clear()


def ensure_collection(client: QdrantClient, collection_name: str | None = None) -> None:
    settings = get_settings()
    target_collection = collection_name or settings.qdrant_collection
    existing = {c.name for c in client.get_collections().collections}
    if target_collection not in existing:
        client.create_collection(
            collection_name=target_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )


def build_tenant_filter(
    kb_id: int,
    doc_type: str | None = None,
    document_id: int | None = None,
    document_ids: Sequence[int] | None = None,
) -> Filter:
    conditions: list[Condition] = [FieldCondition(key="kb_id", match=MatchValue(value=kb_id))]
    if doc_type:
        conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
    if document_id is not None:
        conditions.append(FieldCondition(key="document_id", match=MatchValue(value=document_id)))
    if document_ids:
        conditions.append(
            FieldCondition(key="document_id", match=MatchAny(any=[int(d) for d in document_ids]))
        )
    return Filter(must=conditions)


def search_dense_points(
    client: QdrantClient,
    *,
    query_vector: list[float],
    kb_id: int,
    doc_type: str | None = None,
    document_ids: Sequence[int] | None = None,
    limit: int = 20,
    collection_name: str | None = None,
) -> list[ScoredPoint]:
    settings = get_settings()
    target_collection = collection_name or settings.qdrant_collection
    existing = {c.name for c in client.get_collections().collections}
    if target_collection not in existing:
        return []
    tenant_filter = build_tenant_filter(
        kb_id=kb_id,
        doc_type=doc_type,
        document_ids=document_ids,
    )
    response = client.query_points(
        collection_name=target_collection,
        query=query_vector,
        query_filter=tenant_filter,
        limit=limit,
        with_payload=True,
    )
    return list(response.points)


def upsert_child_points(
    client: QdrantClient,
    points: Sequence[PointStruct],
    collection_name: str | None = None,
) -> None:
    if not points:
        return
    settings = get_settings()
    target_collection = collection_name or settings.qdrant_collection
    ensure_collection(client, collection_name=target_collection)
    client.upsert(collection_name=target_collection, points=list(points), wait=True)


def delete_document_points(
    client: QdrantClient,
    kb_id: int,
    document_id: int,
    collection_name: str | None = None,
) -> None:
    settings = get_settings()
    target_collection = collection_name or settings.qdrant_collection
    existing = {c.name for c in client.get_collections().collections}
    if target_collection not in existing:
        return
    tenant_doc_filter = build_tenant_filter(kb_id=kb_id, document_id=document_id)
    client.delete(
        collection_name=target_collection,
        points_selector=FilterSelector(filter=tenant_doc_filter),
        wait=True,
    )


def count_collection_points(
    client: QdrantClient,
    *,
    kb_id: int | None = None,
    document_id: int | None = None,
    collection_name: str | None = None,
) -> int:
    settings = get_settings()
    target_collection = collection_name or settings.qdrant_collection
    existing = {c.name for c in client.get_collections().collections}
    if target_collection not in existing:
        return 0
    count_filter = (
        build_tenant_filter(kb_id=kb_id, document_id=document_id) if kb_id is not None else None
    )
    result = client.count(
        collection_name=target_collection,
        count_filter=count_filter,
        exact=True,
    )
    return int(result.count)
