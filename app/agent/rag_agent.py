from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import structlog
from openai import AsyncOpenAI
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from app.agent.schemas import CitationItem, ToolTraceItem
from app.core.config import get_settings
from app.db.models import ChatMessage
from app.retrieval.search import HybridSearchEngine, HybridSearchResult, SearchHit

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = (
    "你是企业级多租户 Agentic RAG 知识库与合规助手，请严格遵守以下规则：\n"
    "1. 回答任何知识性、产品参数、法规标准或文案审查问题前，必须先调用合适的工具检索当前知识库：\n"
    "   - 常规知识问答与条款查询：调用 `search_knowledge_base`\n"
    "   - 多文档或多产品参数对比：调用 `compare_documents`\n"
    "   - 审查电商详情页、广告或营销文案合规性：调用 `audit_marketing_copy`\n"
    "2. 严禁脱离证据臆测：所有事实、数值、法规条款均须严格基于工具返回的原文证据，"
    "并在对应句末标注引用角标（如 `[1]`、`[2]`），角标编号必须与工具返回的证据编号一致。\n"
    "3. 安全拒答：一旦工具返回 `REFUSAL_TRIGGERED` 或未检索到相关证据，必须明确告知用户"
    "“当前知识库未收录相关内容，无法基于已有证据回答”，严禁编造或猜测。\n"
    "4. 发起工具调用时请直接调用工具，不要输出“我先检索/我将查询”等前置过渡语；"
    "最终回答使用简洁、结构化的简体中文。"
)

REFUSAL_TOOL_NOTICE = (
    "REFUSAL_TRIGGERED: 当前知识库中未检索到满足相关性阈值的有效证据。"
    "请明确向用户说明知识库未收录相关内容，不要编造或猜测任何答案。"
)


@dataclass
class AgentDeps:
    """Mandatory tenant-scoped dependencies injected into Pydantic AI tools."""

    kb_id: int
    session_id: int
    search_engine: HybridSearchEngine = field(default_factory=HybridSearchEngine)
    traces: list[ToolTraceItem] = field(default_factory=list)
    citations: list[CitationItem] = field(default_factory=list)
    top_rerank_score: float | None = None
    should_refuse: bool = False
    any_grounded_hit: bool = False
    _parent_to_index: dict[int, int] = field(default_factory=dict)

    def register_search_result(self, result: HybridSearchResult) -> list[tuple[int, SearchHit]]:
        """Update refusal/rerank state and assign stable 1-based citation indexes."""
        if result.top_rerank_score is not None and (
            self.top_rerank_score is None or result.top_rerank_score > self.top_rerank_score
        ):
            self.top_rerank_score = result.top_rerank_score

        if result.should_refuse or not result.hits:
            if not self.any_grounded_hit:
                self.should_refuse = True
            return []

        self.any_grounded_hit = True
        self.should_refuse = False

        indexed: list[tuple[int, SearchHit]] = []
        for hit in result.hits:
            idx = self._parent_to_index.get(hit.parent_id)
            if idx is None:
                idx = len(self.citations) + 1
                self._parent_to_index[hit.parent_id] = idx
                self.citations.append(
                    CitationItem(
                        index=idx,
                        document_name=hit.document_name,
                        page_no=hit.page_start,
                        snippet=hit.child_snippet[:300],
                        document_id=hit.document_id,
                        parent_id=hit.parent_id,
                        section_title=hit.section_title,
                        parent_content=hit.parent_content,
                        rerank_score=hit.rerank_score,
                    )
                )
            indexed.append((idx, hit))
        return indexed


def _format_evidence_blocks(indexed_hits: list[tuple[int, SearchHit]]) -> str:
    blocks: list[str] = []
    for idx, hit in indexed_hits:
        score_str = f"{hit.rerank_score:.4f}" if hit.rerank_score is not None else "N/A(RRF)"
        header = (
            f"[{idx}] 文档: {hit.document_name} (doc_id={hit.document_id}, "
            f"类型={hit.doc_type}, 第{hit.page_start}页, 章节={hit.section_title}, "
            f"Rerank={score_str})"
        )
        blocks.append(f"{header}\n{hit.parent_content}")
    return "\n\n---\n\n".join(blocks)


def create_deepseek_model() -> OpenAIChatModel:
    """Build DeepSeek OpenAI-compatible model from .env settings at runtime."""
    settings = get_settings()
    if not settings.deepseek_api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured in .env")
    openai_client = AsyncOpenAI(
        base_url=settings.deepseek_base_url,
        api_key=settings.deepseek_api_key,
        timeout=settings.deepseek_timeout_seconds,
        max_retries=2,
    )
    provider = OpenAIProvider(openai_client=openai_client)
    return OpenAIChatModel(model_name=settings.deepseek_model, provider=provider)


def build_message_history(
    messages: Sequence[ChatMessage],
    max_messages: int = 12,
) -> list[ModelMessage]:
    """Convert persisted ChatMessage rows into Pydantic AI multi-turn message history."""
    recent = list(messages)[-max_messages:]
    history: list[ModelMessage] = []
    for msg in recent:
        if msg.role == "user":
            history.append(ModelRequest(parts=[UserPromptPart(content=msg.content)]))
        elif msg.role == "assistant":
            history.append(ModelResponse(parts=[TextPart(content=msg.content)]))
    return history


rag_agent: Agent[AgentDeps, str] = Agent(
    deps_type=AgentDeps,
    output_type=str,
    system_prompt=SYSTEM_PROMPT,
    retries=2,
)


@rag_agent.tool
async def search_knowledge_base(
    ctx: RunContext[AgentDeps],
    query: str,
    doc_type: str | None = None,
    top_k: int = 5,
) -> str:
    """在当前知识库中执行混合检索与精排，返回带 [n] 引用编号的父块原文证据。"""
    started = time.perf_counter()
    clamped_top_k = max(1, min(top_k, 10))
    result = await ctx.deps.search_engine.search(
        kb_id=ctx.deps.kb_id,
        query=query,
        doc_type=doc_type,
        top_k=clamped_top_k,
    )
    indexed = ctx.deps.register_search_result(result)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    ctx.deps.traces.append(
        ToolTraceItem(
            tool_name="search_knowledge_base",
            arguments={"query": query, "doc_type": doc_type, "top_k": clamped_top_k},
            latency_ms=elapsed_ms,
            hit_count=len(indexed),
            top_rerank_score=result.top_rerank_score,
            should_refuse=result.should_refuse,
        )
    )
    if not indexed:
        return REFUSAL_TOOL_NOTICE
    return _format_evidence_blocks(indexed)


@rag_agent.tool
async def compare_documents(
    ctx: RunContext[AgentDeps],
    topic: str,
    doc_ids: list[int],
) -> str:
    """在当前知识库内按指定主题对比多篇文档内容（严格隔离于当前 kb_id）。"""
    started = time.perf_counter()
    unique_doc_ids = list(dict.fromkeys(int(d) for d in doc_ids if int(d) > 0))[:5]

    all_indexed: list[tuple[int, SearchHit]] = []
    best_score: float | None = None
    all_refused = True

    if unique_doc_ids:
        results = await asyncio.gather(
            *(
                ctx.deps.search_engine.search(
                    kb_id=ctx.deps.kb_id,
                    query=topic,
                    document_ids=[doc_id],
                    top_k=3,
                )
                for doc_id in unique_doc_ids
            )
        )
        for res in results:
            if res.top_rerank_score is not None and (
                best_score is None or res.top_rerank_score > best_score
            ):
                best_score = res.top_rerank_score
            indexed = ctx.deps.register_search_result(res)
            if indexed:
                all_refused = False
                all_indexed.extend(indexed)
    else:
        res = await ctx.deps.search_engine.search(
            kb_id=ctx.deps.kb_id,
            query=topic,
            top_k=6,
        )
        best_score = res.top_rerank_score
        indexed = ctx.deps.register_search_result(res)
        if indexed:
            all_refused = False
            all_indexed.extend(indexed)

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    ctx.deps.traces.append(
        ToolTraceItem(
            tool_name="compare_documents",
            arguments={"topic": topic, "doc_ids": unique_doc_ids},
            latency_ms=elapsed_ms,
            hit_count=len(all_indexed),
            top_rerank_score=best_score,
            should_refuse=all_refused,
        )
    )
    if not all_indexed:
        return REFUSAL_TOOL_NOTICE
    return "以下是多文档对比检索到的原文证据：\n\n" + _format_evidence_blocks(all_indexed)


@rag_agent.tool
async def audit_marketing_copy(
    ctx: RunContext[AgentDeps],
    copy_text: str,
) -> str:
    """审查电商/广告营销文案是否违反当前知识库中的合规监管条款与产品参数限制。"""
    started = time.perf_counter()
    audit_query = f"{copy_text.strip()} 功效宣称 禁用红线 医疗用语 合规要求"

    # Prefer regulation documents first; broaden to entire KB if none matched
    reg_result = await ctx.deps.search_engine.search(
        kb_id=ctx.deps.kb_id,
        query=audit_query,
        doc_type="regulation",
        top_k=5,
    )
    indexed = ctx.deps.register_search_result(reg_result)
    best_score = reg_result.top_rerank_score
    refused = reg_result.should_refuse

    if not indexed:
        broad_result = await ctx.deps.search_engine.search(
            kb_id=ctx.deps.kb_id,
            query=audit_query,
            doc_type=None,
            top_k=5,
        )
        indexed = ctx.deps.register_search_result(broad_result)
        if broad_result.top_rerank_score is not None and (
            best_score is None or broad_result.top_rerank_score > best_score
        ):
            best_score = broad_result.top_rerank_score
        refused = broad_result.should_refuse

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    ctx.deps.traces.append(
        ToolTraceItem(
            tool_name="audit_marketing_copy",
            arguments={"copy_text": copy_text[:120]},
            latency_ms=elapsed_ms,
            hit_count=len(indexed),
            top_rerank_score=best_score,
            should_refuse=refused,
        )
    )
    if not indexed:
        return REFUSAL_TOOL_NOTICE
    return (
        f"待审查文案：{copy_text}\n\n"
        "请严格依据以下法规与产品知识库证据，逐条给出合规判定（合规/不合规）、"
        "风险点、引用依据 `[n]` 与修改建议：\n\n" + _format_evidence_blocks(indexed)
    )
