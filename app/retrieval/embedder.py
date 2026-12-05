from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Protocol

import structlog
from openai import AsyncOpenAI

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


class EmbedderProtocol(Protocol):
    dimension: int

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class BailianEmbedder:
    """OpenAI-compatible async embedding client for Bailian text-embedding-v4."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        dimension: int | None = None,
        batch_size: int = 10,
        timeout_seconds: float = 30.0,
        max_concurrency: int = 4,
        max_retries: int = 3,
        client: AsyncOpenAI | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url or settings.embedding_base_url
        self.api_key = api_key if api_key is not None else settings.embedding_api_key
        self.model = model or settings.embedding_model
        self.dimension = dimension or settings.embedding_dimension
        self.batch_size = max(1, min(batch_size, 10))
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._client = client

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("EMBEDDING_API_KEY is not configured in .env")
            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
        return self._client

    async def _embed_batch(self, batch: list[str], batch_index: int) -> list[list[float]]:
        client = self._get_client()
        last_error: Exception | None = None

        async with self._semaphore:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.embeddings.create(
                        model=self.model,
                        input=batch,
                        dimensions=self.dimension,
                    )
                    ordered = sorted(response.data, key=lambda item: item.index)
                    vectors = [list(item.embedding) for item in ordered]
                    if len(vectors) != len(batch):
                        raise ValueError(
                            f"Embedding count mismatch: expected {len(batch)}, got {len(vectors)}"
                        )
                    for idx, vec in enumerate(vectors):
                        if len(vec) != self.dimension:
                            raise ValueError(
                                f"Embedding dimension mismatch at item {idx}: "
                                f"expected {self.dimension}, got {len(vec)}"
                            )
                    return vectors
                except ValueError:
                    raise
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "embedding_batch_retry",
                        batch_index=batch_index,
                        attempt=attempt + 1,
                        max_attempts=self.max_retries + 1,
                        error=str(exc),
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(min(2.0**attempt, 4.0))

        raise RuntimeError(
            f"Bailian embedding failed for batch {batch_index} after "
            f"{self.max_retries + 1} attempts: {last_error}"
        ) from last_error

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        started = time.perf_counter()
        batches = [
            list(texts[i : i + self.batch_size]) for i in range(0, len(texts), self.batch_size)
        ]
        results = await asyncio.gather(
            *(self._embed_batch(batch, idx) for idx, batch in enumerate(batches))
        )
        flattened = [vector for batch_vectors in results for vector in batch_vectors]
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "embedding_completed",
            model=self.model,
            text_count=len(texts),
            batch_count=len(batches),
            dimension=self.dimension,
            elapsed_ms=elapsed_ms,
        )
        return flattened
