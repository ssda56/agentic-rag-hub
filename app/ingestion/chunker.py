from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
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


def estimate_token_count(text: str) -> int:
    """Fast heuristic token estimate suitable for mixed Chinese/English text."""
    stripped = text.strip()
    if not stripped:
        return 0
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", stripped))
    non_cjk_words = len(re.findall(r"[A-Za-z0-9_]+", stripped))
    other = max(len(stripped) - cjk_chars, 0) // 4
    return max(cjk_chars + non_cjk_words + other // 2, 1)


def split_markdown_parent_child(
    markdown_text: str,
    parent_max_chars: int = 900,
    child_max_chars: int = 260,
    child_overlap: int = 40,
    *,
    default_title: str = "正文",
    page_start: int = 1,
    page_end: int = 1,
) -> list[ChunkBundle]:
    """Split Markdown by headings while keeping tables intact and deriving child chunks."""
    sections: list[tuple[str, str]] = []
    current_title = default_title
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
                bundles.append(
                    _make_bundle(
                        title,
                        parent_buf,
                        child_max_chars,
                        child_overlap,
                        page_start=page_start,
                        page_end=page_end,
                    )
                )
                parent_buf = para
            else:
                parent_buf = f"{parent_buf}\n\n{para}".strip() if parent_buf else para
        if parent_buf:
            bundles.append(
                _make_bundle(
                    title,
                    parent_buf,
                    child_max_chars,
                    child_overlap,
                    page_start=page_start,
                    page_end=page_end,
                )
            )
    return bundles


def split_pages_parent_child(
    pages: Sequence[tuple[int, str]],
    parent_max_chars: int = 900,
    child_max_chars: int = 260,
    child_overlap: int = 40,
) -> list[ChunkBundle]:
    """Split multi-page Markdown, preserving page numbers and carrying headings across pages."""
    bundles: list[ChunkBundle] = []
    active_title = "正文"

    for page_no, markdown_text in pages:
        if not markdown_text.strip():
            continue
        page_bundles = split_markdown_parent_child(
            markdown_text,
            parent_max_chars=parent_max_chars,
            child_max_chars=child_max_chars,
            child_overlap=child_overlap,
            default_title=active_title,
            page_start=page_no,
            page_end=page_no,
        )
        if page_bundles:
            active_title = page_bundles[-1].section_title
            bundles.extend(page_bundles)
        else:
            # Page may only contain a heading; preserve it for subsequent pages.
            headings = [
                re.sub(r"^#{1,4}\s+", "", line).strip()
                for line in markdown_text.splitlines()
                if re.match(r"^#{1,4}\s+", line)
            ]
            if headings:
                active_title = headings[-1]
    return bundles


def _is_markdown_table(block: str) -> bool:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    return (
        len(lines) >= 2
        and lines[0].startswith("|")
        and re.match(r"^\|[\s:|-]+\|?$", lines[1]) is not None
    )


def _split_markdown_table_children(table_text: str, child_max_chars: int) -> list[str]:
    lines = [line.strip() for line in table_text.splitlines() if line.strip()]
    if len(lines) <= 2 or len(table_text) <= child_max_chars:
        return [table_text]
    header = "\n".join(lines[:2])
    children: list[str] = []
    current_rows: list[str] = []
    for row in lines[2:]:
        candidate = "\n".join([header, *current_rows, row])
        if current_rows and len(candidate) > child_max_chars:
            children.append("\n".join([header, *current_rows]))
            current_rows = [row]
        else:
            current_rows.append(row)
    if current_rows:
        children.append("\n".join([header, *current_rows]))
    return children


def _make_bundle(
    title: str,
    parent_text: str,
    child_max_chars: int,
    child_overlap: int,
    *,
    page_start: int = 1,
    page_end: int = 1,
) -> ChunkBundle:
    if len(parent_text) <= child_max_chars:
        children = [parent_text]
    elif _is_markdown_table(parent_text):
        children = _split_markdown_table_children(parent_text, child_max_chars)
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
        page_start=page_start,
        page_end=page_end,
        parent_text=parent_text,
        child_texts=children,
    )
