from __future__ import annotations

from datetime import datetime
from typing import Any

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
