from __future__ import annotations

from dataclasses import dataclass, field

from app.agent.schemas import ToolTraceItem


@dataclass
class AgentDeps:
    """Mandatory tenant-scoped dependencies injected into Pydantic AI tools."""

    kb_id: int
    session_id: int
    traces: list[ToolTraceItem] = field(default_factory=list)
