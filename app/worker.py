from __future__ import annotations

from dataclasses import asdict
from typing import Any

import structlog
from arq.connections import RedisSettings

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import engine
from app.ingestion.pipeline import process_document
from app.retrieval.vector_store import close_qdrant_clients

logger = structlog.get_logger(__name__)


async def process_document_job(ctx: dict[str, Any], document_id: int) -> dict[str, Any]:
    """ARQ background job entrypoint for production ingestion workers."""
    logger.info("arq_process_document_job_started", document_id=document_id)
    result = await process_document(document_id)
    return asdict(result)


async def on_startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    logger.info("arq_worker_started", app_mode=get_settings().app_mode)


async def on_shutdown(ctx: dict[str, Any]) -> None:
    close_qdrant_clients()
    await engine.dispose()
    logger.info("arq_worker_stopped")


class WorkerSettings:
    functions = [process_document_job]
    on_startup = on_startup
    on_shutdown = on_shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_jobs = 4
    job_timeout = 600
