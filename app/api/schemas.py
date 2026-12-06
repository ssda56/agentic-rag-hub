from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeBaseCreate(BaseModel):
    slug: str = Field(
        ...,
        min_length=2,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$",
        description="URL-safe unique identifier for the knowledge base.",
    )
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(default="", max_length=2000)
    retrieval_config: dict[str, Any] = Field(default_factory=dict)


class KnowledgeBaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    slug: str
    name: str
    description: str
    retrieval_config: dict[str, Any]
    document_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int
    filename: str
    file_sha256: str
    doc_type: str
    page_count: int
    status: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    document_id: int
    kb_id: int
    filename: str
    file_sha256: str
    doc_type: str
    status: str
    deduplicated: bool
    job_id: str | None = None


class DocumentDeleteResponse(BaseModel):
    deleted: bool
    kb_id: int
    document_id: int


class ChatSessionCreate(BaseModel):
    title: str = Field(default="新对话", min_length=1, max_length=255)


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int
    title: str
    created_at: datetime
    updated_at: datetime


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    role: str
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    tool_traces: list[dict[str, Any]] = Field(default_factory=list)
    ttft_ms: int | None = None
    total_ms: int | None = None
    token_usage: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ChatStreamRequest(BaseModel):
    kb_id: int = Field(..., ge=1)
    session_id: int | None = Field(default=None, ge=1)
    message: str = Field(..., min_length=1, max_length=4000)


class EvalCaseCreate(BaseModel):
    dataset_version: str = Field(default="v1", min_length=1, max_length=32)
    question: str = Field(..., min_length=1, max_length=2000)
    expected_answer: str = Field(..., min_length=1, max_length=4000)
    expected_doc_ids: list[str] = Field(default_factory=list)
    should_refuse: bool = False


class EvalCaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int
    dataset_version: str
    question: str
    expected_answer: str
    expected_doc_ids: list[str]
    should_refuse: bool
    created_at: datetime


class EvalRunCreate(BaseModel):
    strategy_name: Literal["dense_only", "hybrid_rerank"]
    dataset_version: str = Field(default="v1", min_length=1, max_length=32)


class EvalRunSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kb_id: int
    strategy_name: str
    strategy_config: dict[str, Any]
    metrics_summary: dict[str, Any]
    gate_passed: bool
    created_at: datetime


class EvalRunDetailResponse(EvalRunSummaryResponse):
    case_results: list[dict[str, Any]] = Field(default_factory=list)
