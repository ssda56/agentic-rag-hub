from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api import eval as eval_api
from app.db.models import Document, DocumentStatus, EvalCase, KnowledgeBase
from app.db.session import get_db
from app.eval.judge import DeepSeekJudge, JudgeScore, _apply_refusal_guardrails
from app.eval.runner import EvalRunner, GeneratedAnswer
from app.ingestion.chunker import compute_file_sha256
from app.ingestion.pipeline import process_document, save_document_bytes
from app.main import app
from app.retrieval.reranker import RerankItem, RerankOutcome
from tests.unit.conftest import FakeEmbedder


class _MockJudgeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def create(self, **_kwargs: Any) -> Any:
        content = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class _FakeAnswerGenerator:
    async def generate(
        self,
        *,
        question: str,
        evidence_blocks: Sequence[str],
        refused: bool,
    ) -> GeneratedAnswer:
        if refused or not evidence_blocks:
            return GeneratedAnswer(
                answer="当前知识库未收录相关内容，无法回答。",
                ttft_ms=12,
                generation_ms=25,
            )
        if "净利润" in question:
            return GeneratedAnswer(
                answer="依据上下文未明确提及，但参考文档见 [1]。",
                ttft_ms=15,
                generation_ms=30,
            )
        return GeneratedAnswer(
            answer="儿童含氟牙膏总氟量 0.05%-0.11%，须标注小金盾 [1]。",
            ttft_ms=18,
            generation_ms=40,
        )


class _FakeJudge:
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
        base = JudgeScore(
            faithfulness=0.96,
            faithfulness_reason="回答事实与检索证据完全一致。",
            answer_relevance=0.95,
            answer_relevance_reason="完整准确地回答了核心问题。",
            refusal_correct=True if should_refuse else None,
        )
        return _apply_refusal_guardrails(
            base,
            should_refuse=should_refuse,
            refused_by_system=refused_by_system,
            citation_count=citation_count,
            model_answer=model_answer,
        )


class _QueryAwareReranker:
    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int = 5,
    ) -> RerankOutcome:
        if "净利润" in query:
            return RerankOutcome(items=[RerankItem(index=0, score=0.04)], degraded=False)
        items = [
            RerankItem(index=idx, score=max(0.91 - idx * 0.05, 0.45))
            for idx in range(min(top_n, len(documents)))
        ]
        return RerankOutcome(items=items, degraded=False)


async def test_judge_parses_fenced_json_and_retries_invalid_payload() -> None:
    valid_json = json.dumps(
        {
            "faithfulness": 0.94,
            "faithfulness_reason": "数值与原文一致。",
            "answer_relevance": 0.92,
            "answer_relevance_reason": "直接覆盖了问题核心。",
        },
        ensure_ascii=False,
    )
    completions = _MockJudgeCompletions(
        [
            '{"faithfulness": 1.8}',  # out of [0, 1] range -> triggers Pydantic validation retry
            f"```json\n{valid_json}\n```",
        ]
    )
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    judge = DeepSeekJudge(
        api_key="fake-key",
        max_retries=2,
        client=fake_client,  # type: ignore[arg-type]
    )

    score = await judge.evaluate(
        question="儿童牙膏总氟量范围？",
        expected_answer="0.05%-0.11%",
        model_answer="儿童含氟牙膏总氟量 0.05%-0.11% [1]。",
        retrieved_contexts=["儿童含氟牙膏总氟量一般控制在 0.05%-0.11%。"],
        should_refuse=False,
        refused_by_system=False,
        citation_count=1,
    )
    assert completions.calls == 2
    assert score.faithfulness == 0.94
    assert score.answer_relevance == 0.92
    assert "原文" in score.faithfulness_reason


def test_refusal_guardrail_penalizes_spurious_citations() -> None:
    generous = JudgeScore(
        faithfulness=0.95,
        faithfulness_reason="口头表示未收录。",
        answer_relevance=0.90,
        answer_relevance_reason="说明了未收录。",
        refusal_correct=True,
    )

    # Case A: Spurious inline citation on should_refuse=True -> capped <= 0.40
    penalized = _apply_refusal_guardrails(
        generous,
        should_refuse=True,
        refused_by_system=False,
        citation_count=3,
        model_answer="未收录，详见无关文档 [1]。",
    )
    assert penalized.faithfulness <= 0.40
    assert penalized.refusal_correct is False
    assert "护栏扣分" in penalized.faithfulness_reason

    # Case B: Clean refusal with zero citations -> passes cleanly
    clean = _apply_refusal_guardrails(
        generous,
        should_refuse=True,
        refused_by_system=True,
        citation_count=0,
        model_answer="当前知识库未收录该数据，无法回答。",
    )
    assert clean.faithfulness == 0.95
    assert clean.refusal_correct is True


async def test_eval_ab_runner_and_eval_api_endpoints(
    sqlite_session_factory: Any,
    memory_qdrant: QdrantClient,
    tmp_path: Path,
) -> None:
    async with sqlite_session_factory() as session:
        kb = KnowledgeBase(slug="eval-kb", name="评测库", description="", retrieval_config={})
        session.add(kb)
        await session.commit()
        await session.refresh(kb)
        kb_id = kb.id

    embedder = FakeEmbedder()
    raw = (
        "# 儿童牙膏标准\n\n儿童含氟牙膏总氟量控制在 0.05%-0.11%，包装须标注小金盾标志。"
    ).encode()
    async with sqlite_session_factory() as session:
        doc = Document(
            kb_id=kb_id,
            filename="toothpaste_regulation_excerpt.md",
            file_sha256=compute_file_sha256(raw),
            doc_type="regulation",
            status=DocumentStatus.UPLOADED.value,
        )
        session.add(doc)
        await session.commit()
        await session.refresh(doc)
        doc_id = doc.id

    save_document_bytes(
        kb_id, doc_id, "toothpaste_regulation_excerpt.md", raw, uploads_dir=tmp_path
    )
    await process_document(
        doc_id,
        session_factory=sqlite_session_factory,
        embedder=embedder,
        qdrant_client=memory_qdrant,
        uploads_dir=tmp_path,
    )

    async with sqlite_session_factory() as session:
        session.add(
            EvalCase(
                kb_id=kb_id,
                dataset_version="v1",
                question="儿童含氟牙膏总氟量范围及标志？",
                expected_answer="0.05%-0.11%，小金盾",
                expected_doc_ids=["toothpaste_regulation_excerpt.md"],
                should_refuse=False,
            )
        )
        session.add(
            EvalCase(
                kb_id=kb_id,
                dataset_version="v1",
                question="2026 年第三季度海外工厂净利润是多少？",
                expected_answer="知识库未收录",
                expected_doc_ids=[],
                should_refuse=True,
            )
        )
        await session.commit()

    runner = EvalRunner(
        session_factory=sqlite_session_factory,
        embedder=embedder,
        reranker=_QueryAwareReranker(),
        qdrant_client=memory_qdrant,
        answer_generator=_FakeAnswerGenerator(),
        judge=_FakeJudge(),
    )

    async def _override_get_db() -> AsyncIterator[Any]:
        async with sqlite_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[eval_api.get_eval_runner_dep] = lambda: runner

    try:
        with TestClient(app) as client:
            # 1. /eval dashboard renders cleanly without innerHTML
            page = client.get("/eval")
            assert page.status_code == 200
            assert "innerHTML" not in page.text

            # 2. POST & GET eval cases
            add_case = client.post(
                f"/api/kbs/{kb_id}/eval/cases",
                json={
                    "dataset_version": "v1",
                    "question": "小金盾标志适用于几岁儿童牙膏？",
                    "expected_answer": "12周岁以下儿童",
                    "expected_doc_ids": ["toothpaste_regulation_excerpt.md"],
                    "should_refuse": False,
                },
            )
            assert add_case.status_code == 201
            cases_list = client.get(f"/api/kbs/{kb_id}/eval/cases?dataset_version=v1").json()
            assert len(cases_list) == 3

            # 3. Run dense_only baseline -> refusal case leaks citation -> gate FAILS on faith_min
            dense_res = client.post(
                f"/api/kbs/{kb_id}/eval/runs",
                json={"strategy_name": "dense_only", "dataset_version": "v1"},
            )
            assert dense_res.status_code == 201
            dense_body = dense_res.json()
            assert dense_body["strategy_name"] == "dense_only"
            assert dense_body["gate_passed"] is False
            assert dense_body["metrics_summary"]["checks"]["faithfulness_min"] is False

            # 4. Run hybrid_rerank -> refusal gate blocks irrelevant docs -> gate PASSES!
            hybrid_res = client.post(
                f"/api/kbs/{kb_id}/eval/runs",
                json={"strategy_name": "hybrid_rerank", "dataset_version": "v1"},
            )
            assert hybrid_res.status_code == 201
            hybrid_body = hybrid_res.json()
            assert hybrid_body["strategy_name"] == "hybrid_rerank"
            assert hybrid_body["gate_passed"] is True
            assert hybrid_body["metrics_summary"]["metrics"]["faithfulness"]["min"] >= 0.90
            assert hybrid_body["metrics_summary"]["metrics"]["refusal_accuracy"]["mean"] == 1.0

            # 5. List runs and inspect run detail + tenant isolation
            runs = client.get(f"/api/kbs/{kb_id}/eval/runs").json()
            assert len(runs) == 2
            detail = client.get(f"/api/eval/runs/{hybrid_body['id']}?kb_id={kb_id}").json()
            assert len(detail["case_results"]) == 3
            assert all(c["faithfulness_reason"] for c in detail["case_results"])

            wrong_tenant = client.get(f"/api/eval/runs/{hybrid_body['id']}?kb_id={kb_id + 999}")
            assert wrong_tenant.status_code == 404
    finally:
        app.dependency_overrides.clear()
