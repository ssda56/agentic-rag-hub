from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.logging import configure_logging

configure_logging()

app = FastAPI(title="Agentic RAG Hub", version="0.1.0")
app.mount("/static", StaticFiles(directory="web/static"), name="static")
app.include_router(router)
