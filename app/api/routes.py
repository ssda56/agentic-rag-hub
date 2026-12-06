from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.api.chat import router as chat_router
from app.api.eval import router as eval_router
from app.api.kbs import router as kbs_router
from app.core.config import get_settings

router = APIRouter()
templates = Jinja2Templates(directory="web/templates")

router.include_router(kbs_router)
router.include_router(chat_router)
router.include_router(eval_router)


@router.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    settings = get_settings()
    return templates.TemplateResponse(request, "index.html", {"app_mode": settings.app_mode})


@router.get("/eval", response_class=HTMLResponse)
async def eval_dashboard(request: Request) -> HTMLResponse:
    settings = get_settings()
    return templates.TemplateResponse(request, "eval.html", {"app_mode": settings.app_mode})


@router.get("/health")
async def health() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "mode": settings.app_mode}
