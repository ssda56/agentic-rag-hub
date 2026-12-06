from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class RerankItem:
    index: int
    score: float


@dataclass(frozen=True)
class RerankOutcome:
    items: list[RerankItem]
    degraded: bool = False
    elapsed_ms: int = 0


class RerankerProtocol(Protocol):
    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int = 5,
    ) -> RerankOutcome: ...


def _parse_rerank_results(payload: dict[str, Any], doc_count: int) -> list[RerankItem]:
    raw_results = payload.get("output", {}).get("results")
    if raw_results is None:
        raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("Rerank API response missing results list")

    parsed: list[RerankItem] = []
    for entry in raw_results:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("index")
        score = entry.get("relevance_score", entry.get("score"))
        if isinstance(idx, int) and 0 <= idx < doc_count and isinstance(score, (int, float)):
            parsed.append(RerankItem(index=idx, score=float(score)))
    parsed.sort(key=lambda item: (-item.score, item.index))
    return parsed


class BailianReranker:
    """Async Bailian gte-rerank client with timeout, retries, and graceful RRF degradation."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 15.0,
        max_concurrency: int = 4,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url or settings.rerank_base_url
        self.api_key = api_key if api_key is not None else settings.rerank_api_key
        self.model = model or settings.rerank_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._http_client = http_client

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int = 5,
    ) -> RerankOutcome:
        if not documents:
            return RerankOutcome(items=[], degraded=False, elapsed_ms=0)

        started = time.perf_counter()
        if not self.api_key:
            logger.warning("rerank_degraded_missing_api_key", doc_count=len(documents))
            return RerankOutcome(items=[], degraded=True, elapsed_ms=0)

        capped_top_n = max(1, min(top_n, len(documents)))
        request_body = {
            "model": self.model,
            "input": {
                "query": query,
                "documents": list(documents),
            },
            "parameters": {
                "return_documents": False,
                "top_n": capped_top_n,
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        fallback_tried = False
        async with self._semaphore:
            attempt = 0
            while attempt <= self.max_retries:
                request_body["model"] = self.model
                try:
                    if self._http_client is not None:
                        response = await self._http_client.post(
                            self.base_url,
                            json=request_body,
                            headers=headers,
                            timeout=self.timeout_seconds,
                        )
                    else:
                        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                            response = await client.post(
                                self.base_url,
                                json=request_body,
                                headers=headers,
                            )
                    if (
                        response.status_code == 403
                        and self.model == "gte-rerank"
                        and not fallback_tried
                    ):
                        fallback_tried = True
                        logger.info(
                            "rerank_model_fallback_to_v2",
                            previous_model=self.model,
                            next_model="gte-rerank-v2",
                        )
                        self.model = "gte-rerank-v2"
                        continue
                    response.raise_for_status()
                    items = _parse_rerank_results(response.json(), len(documents))
                    elapsed_ms = int((time.perf_counter() - started) * 1000)
                    logger.info(
                        "rerank_completed",
                        model=self.model,
                        doc_count=len(documents),
                        returned=len(items),
                        top_score=items[0].score if items else None,
                        elapsed_ms=elapsed_ms,
                    )
                    return RerankOutcome(
                        items=items[:capped_top_n],
                        degraded=False,
                        elapsed_ms=elapsed_ms,
                    )
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "rerank_attempt_failed",
                        model=self.model,
                        attempt=attempt + 1,
                        max_attempts=self.max_retries + 1,
                        error=str(exc),
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(min(1.5**attempt, 3.0))
                attempt += 1

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.warning(
            "rerank_degraded_to_rrf",
            model=self.model,
            doc_count=len(documents),
            elapsed_ms=elapsed_ms,
            error=str(last_error),
        )
        return RerankOutcome(items=[], degraded=True, elapsed_ms=elapsed_ms)
