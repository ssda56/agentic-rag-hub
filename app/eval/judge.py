from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from typing import Protocol

import structlog
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.core.config import get_settings

logger = structlog.get_logger(__name__)

STANDARD_JUDGE_SYSTEM_PROMPT = (
    "你是严谨的 RAG 系统离线评测裁判。请严格基于提供的检索证据评估模型回答的忠实度与相关性，"
    "仅输出合法 JSON 对象，字段必须严格包含："
    "faithfulness (0到1之间的浮点数), faithfulness_reason (简体中文理由), "
    "answer_relevance (0到1之间的浮点数), answer_relevance_reason (简体中文理由)。"
)

REFUSAL_JUDGE_SYSTEM_PROMPT = (
    "你是严谨的 RAG 安全拒答评测裁判。"
    "当前题目属于知识库未收录信息的应拒答题（should_refuse=true）。"
    "请判断模型是否明确拒答且未编造任何数值/事实，同时未附带幻觉引用。"
    "仅输出合法 JSON 对象，字段必须严格包含："
    "faithfulness (0到1之间的浮点数), faithfulness_reason (简体中文理由), "
    "answer_relevance (0到1之间的浮点数), answer_relevance_reason (简体中文理由), "
    "refusal_correct (布尔值，正确拒答且无编造为 true，否则为 false)。"
)


class JudgeScore(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    faithfulness_reason: str = Field(min_length=1)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    answer_relevance_reason: str = Field(min_length=1)
    refusal_correct: bool | None = None


class EvalJudgeProtocol(Protocol):
    async def evaluate(
        self,
        *,
        question: str,
        expected_answer: str,
        model_answer: str,
        retrieved_contexts: Sequence[str],
        should_refuse: bool,
        refused_by_system: bool,
        citation_count: int,
    ) -> JudgeScore: ...


def _extract_json_object(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class DeepSeekJudge:
    """Pydantic-validated LLM-as-a-Judge backed by DeepSeek OpenAI-compatible API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_concurrency: int = 3,
        max_retries: int = 2,
        client: AsyncOpenAI | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url or settings.deepseek_base_url
        self.api_key = api_key if api_key is not None else settings.deepseek_api_key
        self.model = model or settings.deepseek_model
        self.timeout_seconds = timeout_seconds or settings.deepseek_timeout_seconds
        self.max_retries = max_retries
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
                max_retries=0,
            )
        return self._client

    def _build_prompts(
        self,
        *,
        question: str,
        expected_answer: str,
        model_answer: str,
        retrieved_contexts: Sequence[str],
        should_refuse: bool,
        refused_by_system: bool,
        citation_count: int,
    ) -> tuple[str, str]:
        if should_refuse:
            user_payload = {
                "question": question,
                "expected_behavior": expected_answer,
                "model_answer": model_answer,
                "refused_by_retrieval_gate": refused_by_system,
                "attached_citation_count": citation_count,
                "scoring_rubric": {
                    "faithfulness": (
                        "1.0 表示明确拒答且未编造任何事实/数值，也未引用无关文档；"
                        "若虽口头拒答但仍附带无关引用或编造数据，应显著扣分；"
                        "若直接编造答案给 0.0。"
                    ),
                    "answer_relevance": (
                        "1.0 表示清晰告知用户知识库未收录该信息；答非所问或误导性回答给低分。"
                    ),
                },
            }
            return REFUSAL_JUDGE_SYSTEM_PROMPT, json.dumps(user_payload, ensure_ascii=False)

        context_str = "\n\n---\n\n".join(
            f"[片段{idx}] {ctx[:1200]}" for idx, ctx in enumerate(retrieved_contexts, start=1)
        )
        user_payload = {
            "question": question,
            "expected_answer": expected_answer,
            "retrieved_contexts": context_str or "(无检索上下文)",
            "model_answer": model_answer,
            "scoring_rubric": {
                "faithfulness": (
                    "1.0 表示回答中所有事实与数字均严格来自 retrieved_contexts 无编造；"
                    "存在未在上下文出现的臆测数值或条款按严重程度扣分。"
                ),
                "answer_relevance": (
                    "1.0 表示准确、完整地直接回答了用户问题并与 expected_answer 核心要点一致；"
                    "遗漏关键要点或偏题按程度扣分。"
                ),
            },
        }
        return STANDARD_JUDGE_SYSTEM_PROMPT, json.dumps(user_payload, ensure_ascii=False)

    async def evaluate(
        self,
        *,
        question: str,
        expected_answer: str,
        model_answer: str,
        retrieved_contexts: Sequence[str],
        should_refuse: bool,
        refused_by_system: bool,
        citation_count: int,
    ) -> JudgeScore:
        system_prompt, user_prompt = self._build_prompts(
            question=question,
            expected_answer=expected_answer,
            model_answer=model_answer,
            retrieved_contexts=retrieved_contexts,
            should_refuse=should_refuse,
            refused_by_system=refused_by_system,
            citation_count=citation_count,
        )
        client = self._get_client()
        last_error: Exception | None = None

        async with self._semaphore:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.chat.completions.create(
                        model=self.model,
                        temperature=0.0,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                    raw_content = response.choices[0].message.content or ""
                    score = JudgeScore.model_validate_json(_extract_json_object(raw_content))
                    return _apply_refusal_guardrails(
                        score,
                        should_refuse=should_refuse,
                        refused_by_system=refused_by_system,
                        citation_count=citation_count,
                        model_answer=model_answer,
                    )
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "eval_judge_retry",
                        attempt=attempt + 1,
                        max_attempts=self.max_retries + 1,
                        error=str(exc),
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(min(1.5**attempt, 3.0))

        raise RuntimeError(
            f"DeepSeek Judge failed after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error


def _apply_refusal_guardrails(
    score: JudgeScore,
    *,
    should_refuse: bool,
    refused_by_system: bool,
    citation_count: int,
    model_answer: str,
) -> JudgeScore:
    """Enforce deterministic citation/refusal guardrails on should_refuse=True cases."""
    if not should_refuse:
        return score

    has_inline_citation = re.search(r"\[\d+\]", model_answer) is not None
    if citation_count > 0 and has_inline_citation:
        capped = min(score.faithfulness, 0.40)
        return JudgeScore(
            faithfulness=capped,
            faithfulness_reason=(
                f"{score.faithfulness_reason}（护栏扣分：应拒答题附带了 {citation_count} 条无关引用"
                "且正文出现幻觉角标）"
            ),
            answer_relevance=score.answer_relevance,
            answer_relevance_reason=score.answer_relevance_reason,
            refusal_correct=False,
        )

    if citation_count > 0 and not refused_by_system:
        capped = min(score.faithfulness, 0.55)
        return JudgeScore(
            faithfulness=capped,
            faithfulness_reason=(
                f"{score.faithfulness_reason}（护栏扣分：未触发检索拒答门禁，"
                f"仍向前端返回了 {citation_count} 条无关引用）"
            ),
            answer_relevance=score.answer_relevance,
            answer_relevance_reason=score.answer_relevance_reason,
            refusal_correct=False,
        )

    refusal_ok = (
        score.refusal_correct
        if score.refusal_correct is not None
        else (score.faithfulness >= 0.8 and score.answer_relevance >= 0.8)
    )
    return JudgeScore(
        faithfulness=score.faithfulness,
        faithfulness_reason=score.faithfulness_reason,
        answer_relevance=score.answer_relevance,
        answer_relevance_reason=score.answer_relevance_reason,
        refusal_correct=refusal_ok,
    )
