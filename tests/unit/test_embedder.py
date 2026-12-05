from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.retrieval.embedder import BailianEmbedder


class _MockEmbeddingsAPI:
    def __init__(self, dimension: int, fail_times: int = 0) -> None:
        self.dimension = dimension
        self.fail_times = fail_times
        self.attempts = 0
        self.batches: list[list[str]] = []

    async def create(
        self,
        *,
        model: str,
        input: list[str],
        dimensions: int,
    ) -> Any:
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise RuntimeError("transient network timeout")
        self.batches.append(list(input))
        items = [
            SimpleNamespace(index=idx, embedding=[float(idx)] * self.dimension)
            for idx in range(len(input))
        ]
        return SimpleNamespace(data=list(reversed(items)))


async def test_embedder_batches_requests_and_preserves_order() -> None:
    api = _MockEmbeddingsAPI(dimension=8)
    fake_client = SimpleNamespace(embeddings=api)
    embedder = BailianEmbedder(
        api_key="test-key",
        dimension=8,
        batch_size=10,
        max_concurrency=2,
        client=fake_client,  # type: ignore[arg-type]
    )
    texts = [f"chunk-{i}" for i in range(25)]
    vectors = await embedder.embed_texts(texts)

    assert len(vectors) == 25
    assert all(len(v) == 8 for v in vectors)
    assert sorted(len(b) for b in api.batches) == [5, 10, 10]
    assert vectors[0][0] == 0.0
    assert vectors[9][0] == 9.0


async def test_embedder_retries_transient_error() -> None:
    api = _MockEmbeddingsAPI(dimension=4, fail_times=1)
    fake_client = SimpleNamespace(embeddings=api)
    embedder = BailianEmbedder(
        api_key="test-key",
        dimension=4,
        batch_size=10,
        max_retries=2,
        client=fake_client,  # type: ignore[arg-type]
    )
    vectors = await embedder.embed_texts(["a", "b"])
    assert len(vectors) == 2
    assert api.attempts == 2


async def test_embedder_raises_on_dimension_mismatch() -> None:
    api = _MockEmbeddingsAPI(dimension=16)
    fake_client = SimpleNamespace(embeddings=api)
    embedder = BailianEmbedder(
        api_key="test-key",
        dimension=8,
        client=fake_client,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        await embedder.embed_texts(["hello"])
