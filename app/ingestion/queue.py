from __future__ import annotations

from collections.abc import Awaitable, Callable

from app.core.config import get_settings


async def enqueue_ingestion_job(
    document_id: int,
    local_runner: Callable[[int], Awaitable[None]] | None = None,
) -> str:
    """Dual-mode dispatcher: in-process execution in local mode, ARQ/Redis in prod mode."""
    settings = get_settings()
    if settings.app_mode == "local":
        if local_runner is not None:
            await local_runner(document_id)
        return f"local-job-{document_id}"

    from arq import create_pool
    from arq.connections import RedisSettings

    pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        job = await pool.enqueue_job("process_document_job", document_id)
        return job.job_id if job is not None else f"arq-job-{document_id}"
    finally:
        await pool.aclose()
