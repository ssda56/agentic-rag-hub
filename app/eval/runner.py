from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import structlog
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.db.models import ChildChunk, Document, DocumentStatus, EvalCase, EvalRun
from app.db.session import AsyncSessionLocal
from app.eval.judge import DeepSeekJudge, EvalJudgeProtocol
from app.eval.metrics import (
    GateThresholds,
    compute_mrr,
    compute_recall_at_k,
    summarize_eval_cases,
)
from app.retrieval.embedder import BailianEmbedder, EmbedderProtocol
from app.retrieval.reranker import BailianReranker, RerankerProtocol
from app.retrieval.search import HybridSearchEngine
from app.retrieval.vector_store import get_qdrant_client, search_dense_points

logger = structlog.get_logger(__name__)

StrategyName = Literal["dense_only", "hybrid_rerank"]
SUPPORTED_STRATEGIES: tuple[StrategyName, ...] = ("dense_only", "hybrid_rerank")

EVAL_ANSWER_SYSTEM_PROMPT = (
    "你是严谨的企业知识库问答助手。请严格依据提供的参考证据回答用户问题，并在关键事实与数值后标注"
    "引用角标 `[1]`、`[2]`。如果参考证据中未包含问题所需的信息，或系统提示 `REFUSAL_TRIGGERED`，"
    "必须明确告知用户“当前知识库未收录相关内容，无法回答”，严禁编造或猜测任何数据。"
)


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    ttft_ms: int
    generation_ms: int


class AnswerGeneratorProtocol(Protocol):
    async def generate(
        self,
        *,
        question: str,
        evidence_blocks: Sequence[str],
        refused: bool,
    ) -> GeneratedAnswer: ...


class DeepSeekAnswerGenerator:
    """Streaming DeepSeek answer generator used across A/B strategies to capture real TTFT."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_concurrency: int = 3,
        client: AsyncOpenAI | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url or settings.deepseek_base_url
        self.api_key = api_key if api_key is not None else settings.deepseek_api_key
        self.model = model or settings.deepseek_model
        self.timeout_seconds = timeout_seconds or settings.deepseek_timeout_seconds
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._client = client

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is not configured in .env")
            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_seconds,
                max_retries=2,
            )
        return self._client

    async def generate(
        self,
        *,
        question: str,
        evidence_blocks: Sequence[str],
        refused: bool,
    ) -> GeneratedAnswer:
        if refused or not evidence_blocks:
            user_prompt = (
                f"用户问题：{question}\n\n"
                "检索状态：REFUSAL_TRIGGERED（当前知识库未检索到满足相关性阈值的证据）。\n"
                "请礼貌且明确地拒答，告知用户知识库未收录相关信息，不要编造答案，也不要添加任何引用角标。"
            )
        else:
            joined = "\n\n---\n\n".join(evidence_blocks)
            user_prompt = (
                f"用户问题：{question}\n\n"
                f"参考证据：\n{joined}\n\n"
                "请严格依据以上参考证据作答，并在对应句末标注 `[1]`、`[2]` 引用角标。"
            )

        started = time.perf_counter()
        ttft_ms: int | None = None
        chunks: list[str] = []
        client = self._get_client()

        async with self._semaphore:
            stream = await client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                stream=True,
                messages=[
                    {"role": "system", "content": EVAL_ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            async for event in stream:
                if not event.choices:
                    continue
                delta = event.choices[0].delta.content
                if delta:
                    if ttft_ms is None:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    chunks.append(delta)

        generation_ms = int((time.perf_counter() - started) * 1000)
        return GeneratedAnswer(
            answer="".join(chunks).strip(),
            ttft_ms=ttft_ms if ttft_ms is not None else generation_ms,
            generation_ms=generation_ms,
        )


@dataclass(frozen=True)
class StrategyRetrievalOutput:
    retrieved_docs: list[str]
    evidence_blocks: list[str]
    contexts: list[str]
    citations: list[dict[str, Any]]
    top_rerank_score: float | None
    refused: bool
    retrieval_ms: int


def get_strategy_config(strategy_name: StrategyName) -> dict[str, Any]:
    settings = get_settings()
    if strategy_name == "dense_only":
        return {
            "mode": "dense_only",
            "use_bm25": False,
            "use_rerank": False,
            "use_parent_expansion": False,
            "top_k": 5,
            "refusal_threshold": None,
        }
    return {
        "mode": "hybrid_rerank",
        "use_bm25": True,
        "use_rerank": True,
        "use_parent_expansion": True,
        "top_k": 5,
        "recall_k": 20,
        "rrf_k": settings.rrf_k,
        "rerank_model": settings.rerank_model,
        "refusal_threshold": settings.rerank_refusal_threshold,
    }


class EvalRunner:
    """Offline A/B evaluation harness executing dense_only vs hybrid_rerank over eval_cases."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        embedder: EmbedderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        qdrant_client: QdrantClient | None = None,
        answer_generator: AnswerGeneratorProtocol | None = None,
        judge: EvalJudgeProtocol | None = None,
        thresholds: GateThresholds | None = None,
        max_concurrency: int = 3,
    ) -> None:
        self._session_factory = session_factory or AsyncSessionLocal
        self._embedder = embedder or BailianEmbedder()
        self._reranker = reranker or BailianReranker()
        self._qdrant_client = qdrant_client
        self._answer_generator = answer_generator or DeepSeekAnswerGenerator()
        self._judge = judge or DeepSeekJudge()
        self._thresholds = thresholds or GateThresholds()
        self._case_semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._hybrid_engine = HybridSearchEngine(
            session_factory=self._session_factory,
            embedder=self._embedder,
            reranker=self._reranker,
            qdrant_client=self._qdrant_client,
        )

    def _get_qdrant(self) -> QdrantClient:
        return self._qdrant_client or get_qdrant_client()

    async def _retrieve_dense_only(
        self, *, kb_id: int, question: str, top_k: int = 5
    ) -> StrategyRetrievalOutput:
        started = time.perf_counter()
        vectors = await self._embedder.embed_texts([question])
        if not vectors:
            return StrategyRetrievalOutput([], [], [], [], None, True, 0)

        points = await asyncio.to_thread(
            search_dense_points,
            self._get_qdrant(),
            query_vector=vectors[0],
            kb_id=kb_id,
            limit=top_k,
        )
        point_ids = [str(pt.id) for pt in points]
        if not point_ids:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return StrategyRetrievalOutput([], [], [], [], None, True, elapsed_ms)

        child_map: dict[str, tuple[ChildChunk, Document]] = {}
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    select(ChildChunk, Document)
                    .join(Document, Document.id == ChildChunk.document_id)
                    .where(
                        ChildChunk.kb_id == kb_id,
                        Document.kb_id == kb_id,
                        Document.status == DocumentStatus.INDEXED.value,
                        ChildChunk.qdrant_point_id.in_(point_ids),
                    )
                )
            ).all()
            for child, doc in rows:
                child_map[child.qdrant_point_id] = (child, doc)

        retrieved_docs: list[str] = []
        evidence_blocks: list[str] = []
        contexts: list[str] = []
        citations: list[dict[str, Any]] = []

        for idx, pt in enumerate(points, start=1):
            entry = child_map.get(str(pt.id))
            if entry is None:
                continue
            child, doc = entry
            if doc.filename not in retrieved_docs:
                retrieved_docs.append(doc.filename)
            payload = pt.payload or {}
            page_no = int(payload.get("page_no", 1) or 1)
            section_title = str(payload.get("section_title", "") or "")
            evidence_blocks.append(
                f"[{idx}] 文档: {doc.filename} (第{page_no}页, 章节={section_title})\n"
                f"{child.content}"
            )
            contexts.append(child.content)
            citations.append(
                {
                    "index": idx,
                    "document_name": doc.filename,
                    "page_no": page_no,
                    "snippet": child.content[:200],
                    "dense_score": round(float(pt.score), 4),
                }
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return StrategyRetrievalOutput(
            retrieved_docs=retrieved_docs,
            evidence_blocks=evidence_blocks,
            contexts=contexts,
            citations=citations,
            top_rerank_score=None,
            refused=len(citations) == 0,
            retrieval_ms=elapsed_ms,
        )

    async def _retrieve_hybrid_rerank(
        self, *, kb_id: int, question: str, top_k: int = 5
    ) -> StrategyRetrievalOutput:
        result = await self._hybrid_engine.search(
            kb_id=kb_id,
            query=question,
            top_k=top_k,
            recall_k=20,
        )
        if result.should_refuse or not result.hits:
            return StrategyRetrievalOutput(
                retrieved_docs=[],
                evidence_blocks=[],
                contexts=[],
                citations=[],
                top_rerank_score=result.top_rerank_score,
                refused=True,
                retrieval_ms=result.elapsed_ms,
            )

        retrieved_docs: list[str] = []
        evidence_blocks: list[str] = []
        contexts: list[str] = []
        citations: list[dict[str, Any]] = []

        for idx, hit in enumerate(result.hits, start=1):
            if hit.document_name not in retrieved_docs:
                retrieved_docs.append(hit.document_name)
            evidence_blocks.append(
                f"[{idx}] 文档: {hit.document_name} (第{hit.page_start}页, "
                f"章节={hit.section_title})\n{hit.parent_content}"
            )
            contexts.append(hit.parent_content)
            citations.append(
                {
                    "index": idx,
                    "document_name": hit.document_name,
                    "page_no": hit.page_start,
                    "snippet": hit.child_snippet[:200],
                    "rerank_score": (
                        round(hit.rerank_score, 4) if hit.rerank_score is not None else None
                    ),
                }
            )

        return StrategyRetrievalOutput(
            retrieved_docs=retrieved_docs,
            evidence_blocks=evidence_blocks,
            contexts=contexts,
            citations=citations,
            top_rerank_score=result.top_rerank_score,
            refused=False,
            retrieval_ms=result.elapsed_ms,
        )

    async def _evaluate_single_case(
        self,
        *,
        kb_id: int,
        case: EvalCase,
        strategy_name: StrategyName,
    ) -> dict[str, Any]:
        async with self._case_semaphore:
            started = time.perf_counter()
            if strategy_name == "dense_only":
                retrieval = await self._retrieve_dense_only(kb_id=kb_id, question=case.question)
            else:
                retrieval = await self._retrieve_hybrid_rerank(kb_id=kb_id, question=case.question)

            generated = await self._answer_generator.generate(
                question=case.question,
                evidence_blocks=retrieval.evidence_blocks,
                refused=retrieval.refused,
            )
            ttft_ms = retrieval.retrieval_ms + generated.ttft_ms
            total_latency_ms = int((time.perf_counter() - started) * 1000)

            recall_at_5 = compute_recall_at_k(
                retrieval.retrieved_docs, list(case.expected_doc_ids), k=5
            )
            mrr = compute_mrr(retrieval.retrieved_docs, list(case.expected_doc_ids))

            judge_score = await self._judge.evaluate(
                question=case.question,
                expected_answer=case.expected_answer,
                model_answer=generated.answer,
                retrieved_contexts=retrieval.contexts,
                should_refuse=case.should_refuse,
                refused_by_system=retrieval.refused,
                citation_count=len(retrieval.citations),
            )

            return {
                "case_id": case.id,
                "question": case.question,
                "expected_answer": case.expected_answer,
                "expected_doc_ids": list(case.expected_doc_ids),
                "should_refuse": case.should_refuse,
                "retrieved_docs": retrieval.retrieved_docs,
                "citations": retrieval.citations,
                "model_answer": generated.answer,
                "refused": retrieval.refused,
                "top_rerank_score": (
                    round(retrieval.top_rerank_score, 4)
                    if retrieval.top_rerank_score is not None
                    else None
                ),
                "recall_at_5": round(recall_at_5, 4),
                "mrr": round(mrr, 4),
                "faithfulness": round(judge_score.faithfulness, 4),
                "faithfulness_reason": judge_score.faithfulness_reason,
                "answer_relevance": round(judge_score.answer_relevance, 4),
                "answer_relevance_reason": judge_score.answer_relevance_reason,
                "refusal_correct": judge_score.refusal_correct,
                "retrieval_ms": retrieval.retrieval_ms,
                "ttft_ms": ttft_ms,
                "latency_ms": total_latency_ms,
            }

    async def run(
        self,
        *,
        kb_id: int,
        strategy_name: StrategyName,
        dataset_version: str = "v1",
    ) -> EvalRun:
        if strategy_name not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unsupported eval strategy '{strategy_name}'. "
                f"Choose from: {', '.join(SUPPORTED_STRATEGIES)}"
            )

        started = time.perf_counter()
        async with self._session_factory() as session:
            cases = list(
                (
                    await session.scalars(
                        select(EvalCase)
                        .where(
                            EvalCase.kb_id == kb_id,
                            EvalCase.dataset_version == dataset_version,
                        )
                        .order_by(EvalCase.id.asc())
                    )
                ).all()
            )
        if not cases:
            raise ValueError(
                f"No eval cases found for kb_id={kb_id}, dataset_version='{dataset_version}'"
            )

        case_results = await asyncio.gather(
            *(
                self._evaluate_single_case(
                    kb_id=kb_id,
                    case=case,
                    strategy_name=strategy_name,
                )
                for case in cases
            )
        )

        metric_rows: list[dict[str, Any]] = [
            {
                "recall_at_5": item["recall_at_5"],
                "mrr": item["mrr"],
                "faithfulness": item["faithfulness"],
                "answer_relevance": item["answer_relevance"],
                "latency_ms": float(item["latency_ms"]),
                "ttft_ms": float(item["ttft_ms"]),
                **(
                    {"refusal_correct": 1.0 if item["refusal_correct"] else 0.0}
                    if item["refusal_correct"] is not None
                    else {}
                ),
            }
            for item in case_results
        ]
        summary = summarize_eval_cases(metric_rows, self._thresholds)
        gate_passed = bool(summary.get("gate_passed", False))
        strategy_config = get_strategy_config(strategy_name)
        strategy_config["dataset_version"] = dataset_version

        async with self._session_factory() as session:
            eval_run = EvalRun(
                kb_id=kb_id,
                strategy_name=strategy_name,
                strategy_config=strategy_config,
                metrics_summary=summary,
                case_results=list(case_results),
                gate_passed=gate_passed,
            )
            session.add(eval_run)
            await session.commit()
            await session.refresh(eval_run)

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "eval_run_completed",
            run_id=eval_run.id,
            kb_id=kb_id,
            strategy_name=strategy_name,
            dataset_version=dataset_version,
            case_count=len(case_results),
            gate_passed=gate_passed,
            metrics=summary.get("metrics"),
            checks=summary.get("checks"),
            elapsed_ms=elapsed_ms,
        )
        return eval_run
