from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkBundle:
    section_title: str
    page_start: int
    page_end: int
    parent_text: str
    child_texts: list[str]


def compute_file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_markdown_parent_child(
    markdown_text: str,
    parent_max_chars: int = 900,
    child_max_chars: int = 260,
    child_overlap: int = 40,
) -> list[ChunkBundle]:
    """Split Markdown by headings while keeping tables intact and deriving child chunks."""
    sections: list[tuple[str, str]] = []
    current_title = "正文"
    buf: list[str] = []

    for line in markdown_text.splitlines():
        if re.match(r"^#{1,4}\s+", line):
            if buf:
                sections.append((current_title, "\n".join(buf).strip()))
                buf = []
            current_title = re.sub(r"^#{1,4}\s+", "", line).strip()
        else:
            buf.append(line)
    if buf:
        sections.append((current_title, "\n".join(buf).strip()))

    bundles: list[ChunkBundle] = []
    for title, body in sections:
        if not body:
            continue
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
        parent_buf = ""
        for para in paragraphs:
            if parent_buf and len(parent_buf) + len(para) + 2 > parent_max_chars:
                bundles.append(_make_bundle(title, parent_buf, child_max_chars, child_overlap))
                parent_buf = para
            else:
                parent_buf = f"{parent_buf}\n\n{para}".strip() if parent_buf else para
        if parent_buf:
            bundles.append(_make_bundle(title, parent_buf, child_max_chars, child_overlap))
    return bundles


def _make_bundle(
    title: str,
    parent_text: str,
    child_max_chars: int,
    child_overlap: int,
) -> ChunkBundle:
    if len(parent_text) <= child_max_chars:
        children = [parent_text]
    else:
        children = []
        step = max(child_max_chars - child_overlap, 50)
        start = 0
        while start < len(parent_text):
            piece = parent_text[start : start + child_max_chars].strip()
            if piece:
                children.append(piece)
            if start + child_max_chars >= len(parent_text):
                break
            start += step
    return ChunkBundle(
        section_title=title,
        page_start=1,
        page_end=1,
        parent_text=parent_text,
        child_texts=children,
    )
