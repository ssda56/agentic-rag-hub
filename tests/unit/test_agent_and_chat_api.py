from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from qdrant_client import QdrantClient
from sqlalchemy import select

from app.agent.rag_agent import AgentDeps, rag_agent
from app.api import chat as chat_api
from app.db.models import ChatMessage, Document, DocumentStatus, KnowledgeBase
from app.db.session import get_db
from app.ingestion.chunker import compute_file_sha256
from app.ingestion.pipeline import process_document, save_document_bytes
from app.main import app
from app.retrieval.reranker import RerankItem, RerankOutcome
from app.retrieval.search import HybridSearchEngine
from tests.unit.conftest import FakeEmbedder


class _QueryAwareFakeReranker:
    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int = 5,
    ) -> RerankOutcome:
        if "净利润" in query:
            return RerankOutcome(
                items=[RerankItem(index=0, score=0.12)],
                degraded=False,
                elapsed_ms=2,
            )
        items = [
            RerankItem(index=idx, score=max(0.92 - idx * 0.05, 0.40))
            for idx in range(min(top_n, len(documents)))
        ]
        return RerankOutcome(items=items, degraded=False, elapsed_ms=2)


def _has_tool_return(messages: list[ModelMessage]) -> bool:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            if any(isinstance(part, ToolReturnPart) for part in msg.parts):
                return True
            break
    return False


def _latest_tool_return_text(messages: list[ModelMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    return str(part.content)
    return ""


def _latest_user_prompt(messages: list[ModelMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in reversed(msg.parts):
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    return part.content
    return ""


def _build_mock_model() -> FunctionModel:
    seen_histories: list[int] = []

    def _sync_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if not _has_tool_return(messages):
            seen_histories.append(len(messages))
            prompt = _latest_user_prompt(messages)
            if "对比" in prompt:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="compare_documents",
                            args={"topic": prompt, "doc_ids": [1, 2]},
                            tool_call_id="call_cmp",
                        )
                    ]
                )
            if "审查" in prompt or "根治" in prompt:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="audit_marketing_copy",
                            args={"copy_text": prompt},
                            tool_call_id="call_audit",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_knowledge_base",
                        args={"query": prompt, "top_k": 5},
                        tool_call_id="call_search",
                    )
                ]
            )
        tool_text = _latest_tool_return_text(messages)
        if "REFUSAL_TRIGGERED" in tool_text:
            return ModelResponse(
                parts=[TextPart(content="当前知识库未收录相关财务数据，无法回答。")]
            )
        return ModelResponse(parts=[TextPart(content="依据知识库证据回答如下 [1]。")])

    async def _stream_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if not _has_tool_return(messages):
            prompt = _latest_user_prompt(messages)
            if "审查" in prompt or "根治" in prompt:
                yield {
                    0: DeltaToolCall(
                        name="audit_marketing_copy",
                        json_args=json.dumps({"copy_text": prompt}, ensure_ascii=False),
                        tool_call_id="call_audit_stream",
                    )
                }
            else:
                yield {
                    0: DeltaToolCall(
                        name="search_knowledge_base",
                        json_args=json.dumps({"query": prompt, "top_k": 5}, ensure_ascii=False),
                        tool_call_id="call_search_stream",
                    )
                }
            return

        tool_text = _latest_tool_return_text(messages)
        if "REFUSAL_TRIGGERED" in tool_text:
            yield "当前知识库未收录相关内容，"
            yield "无法基于已有证据回答。"
        else:
            prior_turns = sum(1 for m in messages if isinstance(m, ModelResponse))
            yield "根据法规与手册，"
            yield f"儿童牙膏须标注小金盾 [1]（历史轮次={prior_turns}）。"

    return FunctionModel(_sync_fn, stream_function=_stream_fn)


async def _prepare_demo_kb(
    session_factory: Any,
    qdrant: QdrantClient,
    tmp_path: Path,
) -> tuple[int, HybridSearchEngine]:
    async with session_factory() as session:
        kb = KnowledgeBase(slug="demo-rag", name="演示库", description="", retrieval_config={})
        session.add(kb)
        await session.commit()
        await session.refresh(kb)
        kb_id = kb.id

    embedder = FakeEmbedder()
    docs = [
        (
            "reg.md",
            "regulation",
            "# 儿童牙膏与禁用红线\n\n儿童含氟牙膏总氟量0.05%-0.11%，须标注小金盾。"
            "严禁宣传根治牙龈出血、杀灭幽门螺杆菌等医疗用语。",
        ),
        (
            "sku.md",
            "product_manual",
            "# 产品参数\n\nOC-01含硝酸钾5%，总氟0.10%；OC-03儿童牙膏总氟0.06%，适用3-12岁。",
        ),
    ]
    for filename, doc_type, md in docs:
        raw = md.encode("utf-8")
        async with session_factory() as session:
            doc = Document(
                kb_id=kb_id,
                filename=filename,
                file_sha256=compute_file_sha256(raw),
                doc_type=doc_type,
                status=DocumentStatus.UPLOADED.value,
            )
            session.add(doc)
            await session.commit()
            await session.refresh(doc)
            doc_id = doc.id
        save_document_bytes(kb_id, doc_id, filename, raw, uploads_dir=tmp_path)
        await process_document(
            doc_id,
            session_factory=session_factory,
            embedder=embedder,
            qdrant_client=qdrant,
            uploads_dir=tmp_path,
        )

    engine = HybridSearchEngine(
        session_factory=session_factory,
        embedder=embedder,
        reranker=_QueryAwareFakeReranker(),
        qdrant_client=qdrant,
    )
    return kb_id, engine


async def test_agent_three_tools_and_refusal(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    kb_id, engine = await _prepare_demo_kb(sqlite_session_factory, memory_qdrant, tmp_path)
    model = _build_mock_model()

    # 1. search_knowledge_base
    deps1 = AgentDeps(kb_id=kb_id, session_id=1, search_engine=engine)
    res1 = await rag_agent.run("儿童含氟牙膏总氟量与小金盾", deps=deps1, model=model)
    assert "[1]" in res1.output
    assert [t.tool_name for t in deps1.traces] == ["search_knowledge_base"]
    assert len(deps1.citations) >= 1
    assert deps1.should_refuse is False

    # 2. compare_documents
    deps2 = AgentDeps(kb_id=kb_id, session_id=1, search_engine=engine)
    await rag_agent.run("对比文档中的儿童含氟与OC-03参数", deps=deps2, model=model)
    assert [t.tool_name for t in deps2.traces] == ["compare_documents"]
    assert len(deps2.citations) >= 2

    # 3. audit_marketing_copy
    deps3 = AgentDeps(kb_id=kb_id, session_id=1, search_engine=engine)
    await rag_agent.run("请审查文案：本牙膏可根治牙龈出血", deps=deps3, model=model)
    assert [t.tool_name for t in deps3.traces] == ["audit_marketing_copy"]
    assert deps3.citations[0].document_name == "reg.md"

    # 4. Safe refusal when rerank score < threshold
    deps4 = AgentDeps(kb_id=kb_id, session_id=1, search_engine=engine)
    res4 = await rag_agent.run("2026年第三季度海外工厂净利润是多少", deps=deps4, model=model)
    assert "未收录" in res4.output
    assert deps4.should_refuse is True
    assert deps4.citations == []
    assert deps4.top_rerank_score == 0.12


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


async def test_sse_chat_stream_multiturn_persistence_and_workbench_page(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    kb_id, engine = await _prepare_demo_kb(sqlite_session_factory, memory_qdrant, tmp_path)
    model = _build_mock_model()

    async def _override_get_db() -> AsyncIterator[Any]:
        async with sqlite_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[chat_api.get_session_factory_dep] = lambda: sqlite_session_factory
    app.dependency_overrides[chat_api.get_search_engine_dep] = lambda: engine
    app.dependency_overrides[chat_api.get_agent_model_dep] = lambda: model

    try:
        with TestClient(app) as client:
            # Workbench HTML loads cleanly without unsafe innerHTML
            page = client.get("/")
            assert page.status_code == 200
            assert "innerHTML" not in page.text

            # Create session
            s_res = client.post(f"/api/kbs/{kb_id}/sessions", json={"title": "合规问答测试"})
            assert s_res.status_code == 201
            session_id = s_res.json()["id"]

            # List sessions
            s_list = client.get(f"/api/kbs/{kb_id}/sessions").json()
            assert len(s_list) == 1
            assert s_list[0]["id"] == session_id

            # Turn 1 SSE stream
            resp1 = client.post(
                "/api/chat/stream",
                json={"kb_id": kb_id, "session_id": session_id, "message": "儿童含氟牙膏标准"},
            )
            assert resp1.status_code == 200
            assert resp1.headers["content-type"].startswith("text/event-stream")
            assert resp1.headers.get("x-accel-buffering") == "no"

            events1 = _parse_sse_events(resp1.text)
            event_names1 = [name for name, _ in events1]
            assert "trace" in event_names1
            assert "citations" in event_names1
            assert "delta" in event_names1
            assert event_names1[-1] == "done"

            done_data1 = dict(events1[-1][1])
            assert done_data1["session_id"] == session_id
            assert done_data1["ttft_ms"] >= 0
            assert done_data1["total_ms"] >= done_data1["ttft_ms"]
            assert done_data1["should_refuse"] is False

            # Turn 2 SSE stream (refusal + verifies multi-turn history passed)
            resp2 = client.post(
                "/api/chat/stream",
                json={"kb_id": kb_id, "session_id": session_id, "message": "2026 Q3 净利润"},
            )
            assert resp2.status_code == 200
            events2 = _parse_sse_events(resp2.text)
            assert events2[-1][0] == "done"
            assert events2[-1][1]["should_refuse"] is True

            # Verify 4 persisted messages (2 user + 2 assistant)
            msgs = client.get(f"/api/sessions/{session_id}/messages?kb_id={kb_id}").json()
            assert len(msgs) == 4
            assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
            assert len(msgs[1]["citations"]) >= 1
            assert len(msgs[1]["tool_traces"]) == 1
            assert msgs[1]["ttft_ms"] is not None
            assert msgs[3]["citations"] == []

            # Cross-KB tenant isolation check
            wrong_kb = client.get(f"/api/sessions/{session_id}/messages?kb_id={kb_id + 999}")
            assert wrong_kb.status_code == 404
    finally:
        app.dependency_overrides.clear()

    # Verify DB rows directly
    async with sqlite_session_factory() as session:
        stored = (
            await session.scalars(select(ChatMessage).where(ChatMessage.session_id == session_id))
        ).all()
        assert len(stored) == 4
