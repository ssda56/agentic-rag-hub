from __future__ import annotations

from pydantic import BaseModel, Field


class CitationItem(BaseModel):
    index: int = Field(ge=1)
    document_name: str
    page_no: int = Field(ge=1)
    snippet: str


class ToolTraceItem(BaseModel):
    tool_name: str
    arguments: dict[str, object] = Field(default_factory=dict)
    latency_ms: int = Field(ge=0)
    hit_count: int = Field(ge=0)
