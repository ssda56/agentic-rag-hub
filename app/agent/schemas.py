from __future__ import annotations

from pydantic import BaseModel, Field


class CitationItem(BaseModel):
    index: int = Field(ge=1)
    document_name: str
    page_no: int = Field(ge=1)
    snippet: str
    document_id: int | None = None
    parent_id: int | None = None
    section_title: str = ""
    parent_content: str = ""
    rerank_score: float | None = None


class ToolTraceItem(BaseModel):
    tool_name: str
    arguments: dict[str, object] = Field(default_factory=dict)
    latency_ms: int = Field(ge=0)
    hit_count: int = Field(ge=0)
    top_rerank_score: float | None = None
    should_refuse: bool = False
