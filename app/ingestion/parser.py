from __future__ import annotations

import asyncio
import base64
import io
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import docx
import pdfplumber
import structlog
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from openai import AsyncOpenAI

from app.core.config import get_settings

logger = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".md", ".docx", ".pdf"})
PDF_OCR_MIN_CHARS = 80
OCR_SYSTEM_PROMPT = (
    "请完整识别图片中的文字与表格内容，直接输出结构清晰的 Markdown。"
    "保留标题层级（# / ## / ###）和 Markdown 表格格式，不要添加额外解释。"
)

OcrFunc = Callable[[bytes, int], Awaitable[str]]


@dataclass(frozen=True)
class ParsedPage:
    page_no: int
    markdown: str
    ocr_used: bool = False


@dataclass(frozen=True)
class ParsedDocument:
    pages: list[ParsedPage]
    page_count: int
    source_format: str


def _escape_md_cell(value: str | None) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"\s*\n\s*", " ", value.strip())
    return cleaned.replace("|", "\\|")


def rows_to_markdown_table(rows: list[list[str | None]]) -> str:
    """Convert extracted 2D table cells into a valid Markdown table."""
    normalized: list[list[str]] = []
    for row in rows:
        cells = [_escape_md_cell(cell) for cell in row]
        if any(cells):
            normalized.append(cells)
    if not normalized:
        return ""

    col_count = max(len(r) for r in normalized)
    padded = [r + [""] * (col_count - len(r)) for r in normalized]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, separator, *body_lines])


class BailianOcrClient:
    """Bounded async OCR client using Bailian OpenAI-compatible qwen-vl-ocr."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 60.0,
        max_concurrency: int = 3,
        max_retries: int = 2,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url or settings.vlm_base_url
        self.api_key = api_key if api_key is not None else settings.vlm_api_key
        self.model = model or settings.vlm_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._client = (
            AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
            if self.api_key
            else None
        )

    async def ocr_png(self, png_bytes: bytes, page_no: int) -> str:
        if self._client is None:
            logger.warning("ocr_skipped_missing_api_key", page_no=page_no)
            return ""

        data_url = f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"
        last_error: Exception | None = None

        async with self._semaphore:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await self._client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": OCR_SYSTEM_PROMPT},
                                    {"type": "image_url", "image_url": {"url": data_url}},
                                ],
                            }
                        ],
                    )
                    content = response.choices[0].message.content or ""
                    logger.info(
                        "pdf_page_ocr_succeeded",
                        page_no=page_no,
                        model=self.model,
                        chars=len(content.strip()),
                    )
                    return content.strip()
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "pdf_page_ocr_retry",
                        page_no=page_no,
                        attempt=attempt + 1,
                        max_attempts=self.max_retries + 1,
                        error=str(exc),
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(min(2.0**attempt, 4.0))

        raise RuntimeError(f"Bailian OCR failed on page {page_no}: {last_error}") from last_error


def _parse_markdown(data: bytes) -> ParsedDocument:
    text = data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").strip()
    pages = [ParsedPage(page_no=1, markdown=text, ocr_used=False)] if text else []
    return ParsedDocument(pages=pages, page_count=max(len(pages), 1), source_format="md")


def _paragraph_to_markdown(paragraph: Paragraph) -> str:
    text = paragraph.text.strip()
    if not text:
        return ""
    style_name = (paragraph.style.name or "").strip().lower() if paragraph.style else ""
    heading_match = re.match(r"heading\s+(\d+)", style_name)
    if heading_match:
        level = min(max(int(heading_match.group(1)), 1), 4)
        return f"{'#' * level} {text}"
    if style_name == "title":
        return f"# {text}"
    return text


def _has_explicit_page_break(paragraph: Paragraph) -> bool:
    for elem in paragraph._p.iter():
        if (
            elem.tag.endswith("}br")
            and elem.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type")
            == "page"
        ):
            return True
    return False


def _parse_docx(data: bytes) -> ParsedDocument:
    document = docx.Document(io.BytesIO(data))
    pages_blocks: list[list[str]] = [[]]

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            md_line = _paragraph_to_markdown(paragraph)
            if md_line:
                pages_blocks[-1].append(md_line)
            if _has_explicit_page_break(paragraph) and pages_blocks[-1]:
                pages_blocks.append([])
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            md_table = rows_to_markdown_table(rows)
            if md_table:
                pages_blocks[-1].append(md_table)

    pages: list[ParsedPage] = []
    for idx, blocks in enumerate(pages_blocks, start=1):
        merged = "\n\n".join(blocks).strip()
        if merged:
            pages.append(ParsedPage(page_no=idx, markdown=merged, ocr_used=False))
    return ParsedDocument(pages=pages, page_count=max(len(pages), 1), source_format="docx")


def _extract_pdf_page_content(page: Any) -> tuple[str, int]:
    """Extract text and tables from one pdfplumber page; return (markdown, effective_chars)."""
    raw_text = (page.extract_text() or "").strip()
    raw_tables = page.extract_tables() or []
    table_markdowns = [md for table in raw_tables if (md := rows_to_markdown_table(table))]

    blocks: list[str] = []
    if raw_text:
        blocks.append(raw_text)
    if table_markdowns:
        blocks.extend(table_markdowns)

    combined = "\n\n".join(blocks).strip()
    effective_chars = len(re.sub(r"\s+", "", combined))
    return combined, effective_chars


def _render_pdf_page_png(page: Any, resolution: int = 150) -> bytes:
    page_image = page.to_image(resolution=resolution)
    buf = io.BytesIO()
    page_image.original.save(buf, format="PNG")
    return buf.getvalue()


def _extract_pdf_pages_sync(data: bytes) -> tuple[int, list[tuple[int, str, int, bytes | None]]]:
    """Run CPU-bound pdfplumber extraction in a worker thread."""
    extracted: list[tuple[int, str, int, bytes | None]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        page_count = len(pdf.pages)
        for page_no, page in enumerate(pdf.pages, start=1):
            combined, effective_chars = _extract_pdf_page_content(page)
            png_bytes: bytes | None = None
            if effective_chars < PDF_OCR_MIN_CHARS:
                png_bytes = _render_pdf_page_png(page)
            extracted.append((page_no, combined, effective_chars, png_bytes))
    return page_count, extracted


async def _parse_pdf(data: bytes, ocr_fn: OcrFunc | None = None) -> ParsedDocument:
    page_count, extracted = await asyncio.to_thread(_extract_pdf_pages_sync, data)
    active_ocr_fn = ocr_fn or BailianOcrClient().ocr_png

    pages: list[ParsedPage] = []
    for page_no, combined, effective_chars, png_bytes in extracted:
        if effective_chars < PDF_OCR_MIN_CHARS and png_bytes is not None:
            logger.info(
                "pdf_page_triggering_ocr_fallback",
                page_no=page_no,
                effective_chars=effective_chars,
                threshold=PDF_OCR_MIN_CHARS,
            )
            ocr_text = (await active_ocr_fn(png_bytes, page_no)).strip()
            if ocr_text:
                pages.append(ParsedPage(page_no=page_no, markdown=ocr_text, ocr_used=True))
                continue
        if combined:
            pages.append(ParsedPage(page_no=page_no, markdown=combined, ocr_used=False))

    return ParsedDocument(pages=pages, page_count=max(page_count, 1), source_format="pdf")


async def parse_document(
    data: bytes,
    filename: str,
    *,
    ocr_fn: OcrFunc | None = None,
) -> ParsedDocument:
    """Parse .md, .docx, or .pdf bytes into structure-preserving Markdown pages."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file format '{ext or '<none>'}'. Supported: {supported}")
    if ext == ".md":
        return _parse_markdown(data)
    if ext == ".docx":
        return await asyncio.to_thread(_parse_docx, data)
    return await _parse_pdf(data, ocr_fn=ocr_fn)
