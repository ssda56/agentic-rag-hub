from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.logging import configure_logging
from app.db.session import engine
from app.retrieval.vector_store import close_qdrant_clients

configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    close_qdrant_clients()
    await engine.dispose()


app = FastAPI(title="Agentic RAG Hub", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="web/static"), name="static")
app.include_router(router)
