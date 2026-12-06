from __future__ import annotations

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import (
    EvalCaseCreate,
    EvalCaseResponse,
    EvalRunCreate,
    EvalRunDetailResponse,
    EvalRunSummaryResponse,
)
from app.db.models import EvalCase, EvalRun, KnowledgeBase
from app.db.session import get_db
from app.eval.runner import EvalRunner

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["eval"])


def get_eval_runner_dep() -> EvalRunner:
    return EvalRunner()


@router.get("/api/kbs/{kb_id}/eval/cases", response_model=list[EvalCaseResponse])
async def list_eval_cases(
    kb_id: int,
    db: Annotated[AsyncSession, Depends(get_db)],
    dataset_version: Annotated[str | None, Query(max_length=32)] = None,
) -> list[EvalCaseResponse]:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )
    stmt = select(EvalCase).where(EvalCase.kb_id == kb_id)
    if dataset_version:
        stmt = stmt.where(EvalCase.dataset_version == dataset_version)
    rows = (await db.scalars(stmt.order_by(EvalCase.id.asc()))).all()
    return [EvalCaseResponse.model_validate(row) for row in rows]


@router.post(
    "/api/kbs/{kb_id}/eval/cases",
    response_model=EvalCaseResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_eval_case(
    kb_id: int,
    payload: EvalCaseCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> EvalCaseResponse:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )
    row = EvalCase(
        kb_id=kb_id,
        dataset_version=payload.dataset_version.strip(),
        question=payload.question.strip(),
        expected_answer=payload.expected_answer.strip(),
        expected_doc_ids=[doc.strip() for doc in payload.expected_doc_ids if doc.strip()],
        should_refuse=payload.should_refuse,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return EvalCaseResponse.model_validate(row)


@router.post(
    "/api/kbs/{kb_id}/eval/runs",
    response_model=EvalRunDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_eval_run(
    kb_id: int,
    payload: EvalRunCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
    runner: Annotated[EvalRunner, Depends(get_eval_runner_dep)],
) -> EvalRunDetailResponse:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )
    try:
        run_row = await runner.run(
            kb_id=kb_id,
            strategy_name=payload.strategy_name,
            dataset_version=payload.dataset_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return EvalRunDetailResponse.model_validate(run_row)


@router.get("/api/kbs/{kb_id}/eval/runs", response_model=list[EvalRunSummaryResponse])
async def list_eval_runs(
    kb_id: int,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[EvalRunSummaryResponse]:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )
    rows = (
        await db.scalars(select(EvalRun).where(EvalRun.kb_id == kb_id).order_by(EvalRun.id.desc()))
    ).all()
    return [EvalRunSummaryResponse.model_validate(row) for row in rows]


@router.get("/api/eval/runs/{run_id}", response_model=EvalRunDetailResponse)
async def get_eval_run_detail(
    run_id: int,
    db: Annotated[AsyncSession, Depends(get_db)],
    kb_id: Annotated[int | None, Query(ge=1)] = None,
) -> EvalRunDetailResponse:
    stmt = select(EvalRun).where(EvalRun.id == run_id)
    if kb_id is not None:
        stmt = stmt.where(EvalRun.kb_id == kb_id)
    row = await db.scalar(stmt)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run {run_id} not found",
        )
    return EvalRunDetailResponse.model_validate(row)
