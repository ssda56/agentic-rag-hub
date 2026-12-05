from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    VectorParams,
)

from app.core.config import get_settings


def create_qdrant_client() -> QdrantClient:
    """Return embedded Qdrant in local mode or HTTP Qdrant in prod mode."""
    settings = get_settings()
    if settings.app_mode == "local":
        Path(settings.qdrant_local_path).mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=settings.qdrant_local_path)
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(client: QdrantClient) -> None:
    settings = get_settings()
    existing = {c.name for c in client.get_collections().collections}
    if settings.qdrant_collection not in existing:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )


def build_tenant_filter(kb_id: int, doc_type: str | None = None) -> Filter:
    conditions: list[Condition] = [FieldCondition(key="kb_id", match=MatchValue(value=kb_id))]
    if doc_type:
        conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
    return Filter(must=conditions)
