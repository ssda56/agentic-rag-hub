from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.mysql import BIGINT, MEDIUMTEXT
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.db.models import Base


@compiles(BIGINT, "sqlite")
def _compile_bigint_sqlite(type_: Any, compiler: Any, **kw: Any) -> str:
    return "INTEGER"


@compiles(MEDIUMTEXT, "sqlite")
def _compile_mediumtext_sqlite(type_: Any, compiler: Any, **kw: Any) -> str:
    return "TEXT"


class _AsyncSessionAdapter:
    """Minimal AsyncSession-compatible adapter over an in-memory sync SQLite Session."""

    def __init__(self, sync_session: Session) -> None:
        self._session = sync_session

    def add(self, instance: Any) -> None:
        self._session.add(instance)

    async def commit(self) -> None:
        self._session.commit()

    async def rollback(self) -> None:
        self._session.rollback()

    async def flush(self) -> None:
        self._session.flush()

    async def refresh(self, instance: Any) -> None:
        self._session.refresh(instance)

    async def delete(self, instance: Any) -> None:
        self._session.delete(instance)

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.execute(statement, *args, **kwargs)

    async def scalar(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalar(statement, *args, **kwargs)

    async def scalars(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return self._session.scalars(statement, *args, **kwargs)

    async def close(self) -> None:
        self._session.close()

    async def __aenter__(self) -> _AsyncSessionAdapter:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._session.close()


class _FakeSessionFactory:
    def __init__(self, sync_maker: sessionmaker[Session]) -> None:
        self._sync_maker = sync_maker

    def __call__(self) -> _AsyncSessionAdapter:
        return _AsyncSessionAdapter(self._sync_maker())


class FakeEmbedder:
    """Deterministic local fake embedder with configurable dimension and failure injection."""

    def __init__(self, dimension: int | None = None, fail_with: Exception | None = None) -> None:
        self.dimension = dimension or get_settings().embedding_dimension
        self.fail_with = fail_with
        self.calls: list[list[str]] = []

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail_with is not None:
            raise self.fail_with
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            seed = float((sum(ord(ch) for ch in text) + idx) % 97 + 1) / 100.0
            vec = [0.0] * self.dimension
            vec[0] = seed
            vec[1] = 1.0 - seed
            vectors.append(vec)
        return vectors


@pytest.fixture()
def sqlite_session_factory() -> Iterator[Any]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection: Any, connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    sync_maker = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield _FakeSessionFactory(sync_maker)
    finally:
        engine.dispose()


@pytest.fixture()
def memory_qdrant() -> Iterator[QdrantClient]:
    client = QdrantClient(":memory:")
    try:
        yield client
    finally:
        client.close()
