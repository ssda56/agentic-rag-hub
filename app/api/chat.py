from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic_ai import Agent
from pydantic_ai.messages import (
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
)
from pydantic_ai.models import Model
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.rag_agent import (
    AgentDeps,
    build_message_history,
    create_deepseek_model,
    rag_agent,
)
from app.api.schemas import (
    ChatMessageResponse,
    ChatSessionCreate,
    ChatSessionResponse,
    ChatStreamRequest,
)
from app.db.models import ChatMessage, ChatSession, KnowledgeBase
from app.db.session import AsyncSessionLocal, get_db
from app.retrieval.search import HybridSearchEngine

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["chat"])


def get_session_factory_dep() -> async_sessionmaker[AsyncSession]:
    return AsyncSessionLocal


def get_search_engine_dep() -> HybridSearchEngine:
    return HybridSearchEngine()


def get_agent_model_dep() -> Model:
    return create_deepseek_model()


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _extract_token_usage(stream_result: Any) -> dict[str, int]:
    usage = stream_result.usage
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    requests = int(getattr(usage, "requests", 0) or 0)
    tool_calls = int(getattr(usage, "tool_calls", 0) or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "requests": requests,
        "tool_calls": tool_calls,
    }


@router.post(
    "/api/kbs/{kb_id}/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_chat_session(
    kb_id: int,
    payload: ChatSessionCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ChatSessionResponse:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )
    session_row = ChatSession(kb_id=kb_id, title=payload.title.strip() or "新对话")
    db.add(session_row)
    await db.commit()
    await db.refresh(session_row)
    return ChatSessionResponse.model_validate(session_row)


@router.get("/api/kbs/{kb_id}/sessions", response_model=list[ChatSessionResponse])
async def list_chat_sessions(
    kb_id: int,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ChatSessionResponse]:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {kb_id} not found",
        )
    rows = (
        await db.scalars(
            select(ChatSession)
            .where(ChatSession.kb_id == kb_id)
            .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
        )
    ).all()
    return [ChatSessionResponse.model_validate(row) for row in rows]


@router.get("/api/sessions/{session_id}/messages", response_model=list[ChatMessageResponse])
async def list_session_messages(
    session_id: int,
    db: Annotated[AsyncSession, Depends(get_db)],
    kb_id: Annotated[int | None, Query(ge=1)] = None,
) -> list[ChatMessageResponse]:
    stmt = select(ChatSession).where(ChatSession.id == session_id)
    if kb_id is not None:
        stmt = stmt.where(ChatSession.kb_id == kb_id)
    session_row = await db.scalar(stmt)
    if session_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session {session_id} not found",
        )
    rows = (
        await db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
    ).all()
    return [ChatMessageResponse.model_validate(row) for row in rows]


@router.post("/api/chat/stream")
async def stream_chat(
    payload: ChatStreamRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    session_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory_dep)],
    search_engine: Annotated[HybridSearchEngine, Depends(get_search_engine_dep)],
    agent_model: Annotated[Model, Depends(get_agent_model_dep)],
) -> StreamingResponse:
    kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == payload.kb_id))
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base {payload.kb_id} not found",
        )

    user_message = payload.message.strip()
    if not user_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message must not be empty",
        )

    if payload.session_id is not None:
        session_row = await db.scalar(
            select(ChatSession).where(
                ChatSession.id == payload.session_id,
                ChatSession.kb_id == payload.kb_id,
            )
        )
        if session_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat session {payload.session_id} not found in KB {payload.kb_id}",
            )
    else:
        session_row = ChatSession(
            kb_id=payload.kb_id,
            title=user_message[:32],
        )
        db.add(session_row)
        await db.commit()
        await db.refresh(session_row)

    # Load prior turn history before persisting the current user turn
    prior_messages = (
        await db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_row.id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
    ).all()
    message_history = build_message_history(prior_messages)

    if session_row.title == "新对话" and not prior_messages:
        session_row.title = user_message[:32]

    user_row = ChatMessage(
        session_id=session_row.id,
        role="user",
        content=user_message,
        citations=[],
        tool_traces=[],
        token_usage={},
    )
    db.add(user_row)
    session_row.updated_at = datetime.now()
    await db.commit()

    kb_id = payload.kb_id
    session_id = session_row.id

    async def event_generator() -> AsyncIterator[str]:
        started = time.perf_counter()
        ttft_ms: int | None = None
        deps = AgentDeps(
            kb_id=kb_id,
            session_id=session_id,
            search_engine=search_engine,
        )
        assistant_chunks: list[str] = []
        emitted_trace_count = 0
        citations_emitted = False

        def _citations_event_data() -> dict[str, Any]:
            return {
                "citations": [c.model_dump(mode="json") for c in deps.citations],
                "top_rerank_score": deps.top_rerank_score,
                "should_refuse": deps.should_refuse,
            }

        try:
            async with rag_agent.iter(
                user_message,
                deps=deps,
                message_history=message_history or None,
                model=agent_model,
            ) as agent_run:
                async for node in agent_run:
                    if Agent.is_model_request_node(node):
                        turn_has_tool_calls = False
                        turn_text_chunks: list[str] = []
                        stream_live = emitted_trace_count > 0

                        async with node.stream(agent_run.ctx) as request_stream:
                            async for event in request_stream:
                                if isinstance(event, PartStartEvent):
                                    if isinstance(event.part, ToolCallPart):
                                        turn_has_tool_calls = True
                                    elif isinstance(event.part, TextPart) and event.part.content:
                                        chunk = event.part.content
                                        turn_text_chunks.append(chunk)
                                        if stream_live:
                                            if not citations_emitted:
                                                citations_emitted = True
                                                yield _format_sse(
                                                    "citations", _citations_event_data()
                                                )
                                            if ttft_ms is None:
                                                ttft_ms = int(
                                                    (time.perf_counter() - started) * 1000
                                                )
                                            yield _format_sse("delta", {"delta": chunk})
                                elif isinstance(event, PartDeltaEvent):
                                    if isinstance(event.delta, ToolCallPartDelta):
                                        turn_has_tool_calls = True
                                    elif (
                                        isinstance(event.delta, TextPartDelta)
                                        and event.delta.content_delta
                                    ):
                                        chunk = event.delta.content_delta
                                        turn_text_chunks.append(chunk)
                                        if stream_live:
                                            if not citations_emitted:
                                                citations_emitted = True
                                                yield _format_sse(
                                                    "citations", _citations_event_data()
                                                )
                                            if ttft_ms is None:
                                                ttft_ms = int(
                                                    (time.perf_counter() - started) * 1000
                                                )
                                            yield _format_sse("delta", {"delta": chunk})

                        if not turn_has_tool_calls and turn_text_chunks:
                            if not stream_live:
                                if not citations_emitted:
                                    citations_emitted = True
                                    yield _format_sse("citations", _citations_event_data())
                                for chunk in turn_text_chunks:
                                    if ttft_ms is None:
                                        ttft_ms = int((time.perf_counter() - started) * 1000)
                                    yield _format_sse("delta", {"delta": chunk})
                            assistant_chunks = list(turn_text_chunks)

                    elif Agent.is_call_tools_node(node):
                        async with node.stream(agent_run.ctx) as tool_stream:
                            async for _tool_event in tool_stream:
                                pass
                        while emitted_trace_count < len(deps.traces):
                            yield _format_sse(
                                "trace",
                                deps.traces[emitted_trace_count].model_dump(mode="json"),
                            )
                            emitted_trace_count += 1
                        citations_emitted = True
                        yield _format_sse("citations", _citations_event_data())

                run_result = agent_run.result
                if not assistant_chunks and run_result is not None and run_result.output:
                    fallback_text = str(run_result.output)
                    if not citations_emitted:
                        citations_emitted = True
                        yield _format_sse("citations", _citations_event_data())
                    if ttft_ms is None:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    assistant_chunks.append(fallback_text)
                    yield _format_sse("delta", {"delta": fallback_text})

                token_usage = (
                    _extract_token_usage(run_result)
                    if run_result is not None
                    else {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "requests": 0,
                        "tool_calls": 0,
                    }
                )

            full_answer = "".join(assistant_chunks)
            total_ms = int((time.perf_counter() - started) * 1000)
            if ttft_ms is None:
                ttft_ms = total_ms

            traces_payload = [t.model_dump(mode="json") for t in deps.traces]
            citations_payload = [c.model_dump(mode="json") for c in deps.citations]

            async with session_factory() as persist_db:
                assistant_row = ChatMessage(
                    session_id=session_id,
                    role="assistant",
                    content=full_answer,
                    citations=citations_payload,
                    tool_traces=traces_payload,
                    ttft_ms=ttft_ms,
                    total_ms=total_ms,
                    token_usage=token_usage,
                )
                persist_db.add(assistant_row)
                sess = await persist_db.scalar(
                    select(ChatSession).where(ChatSession.id == session_id)
                )
                if sess is not None:
                    sess.updated_at = datetime.now()
                await persist_db.commit()
                await persist_db.refresh(assistant_row)
                assistant_msg_id = assistant_row.id

            logger.info(
                "chat_stream_completed",
                kb_id=kb_id,
                session_id=session_id,
                message_id=assistant_msg_id,
                tool_count=len(traces_payload),
                citation_count=len(citations_payload),
                top_rerank_score=deps.top_rerank_score,
                should_refuse=deps.should_refuse,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
            )

            # 4. Emit completion event
            yield _format_sse(
                "done",
                {
                    "session_id": session_id,
                    "message_id": assistant_msg_id,
                    "ttft_ms": ttft_ms,
                    "total_ms": total_ms,
                    "token_usage": token_usage,
                    "top_rerank_score": deps.top_rerank_score,
                    "should_refuse": deps.should_refuse,
                },
            )
        except Exception as exc:
            logger.error(
                "chat_stream_failed",
                kb_id=kb_id,
                session_id=session_id,
                error=str(exc),
            )
            yield _format_sse("error", {"error": "模型响应异常，请稍后重试。"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
