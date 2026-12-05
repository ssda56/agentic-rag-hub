from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import docx
import pytest
from PIL import Image

from app.ingestion import parser as parser_mod
from app.ingestion.parser import parse_document, rows_to_markdown_table


def _build_sample_docx_bytes() -> bytes:
    document = docx.Document()
    document.add_heading("第一章 监管要点", level=1)
    document.add_paragraph("牙膏实行备案管理，功效宣称需具备科学依据。")
    table = document.add_table(rows=2, cols=3)
    table.cell(0, 0).text = "SKU"
    table.cell(0, 1).text = "总氟量"
    table.cell(0, 2).text = "人群"
    table.cell(1, 0).text = "OC-01"
    table.cell(1, 1).text = "0.10%"
    table.cell(1, 2).text = "成人敏感"
    document.add_heading("第二章 警示用语", level=2)
    document.add_paragraph("儿童牙膏须标注小金盾。")
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


async def test_parse_markdown_document() -> None:
    raw = "# 标题一\n\n正文内容包含表格与条款。".encode()
    parsed = await parse_document(raw, "spec.md")
    assert parsed.source_format == "md"
    assert parsed.page_count == 1
    assert len(parsed.pages) == 1
    assert parsed.pages[0].page_no == 1
    assert "# 标题一" in parsed.pages[0].markdown


async def test_parse_docx_preserves_headings_order_and_markdown_table() -> None:
    raw = _build_sample_docx_bytes()
    parsed = await parse_document(raw, "manual.docx")
    assert parsed.source_format == "docx"
    assert parsed.page_count == 1
    md = parsed.pages[0].markdown
    assert "# 第一章 监管要点" in md
    assert "| SKU | 总氟量 | 人群 |" in md
    assert "| OC-01 | 0.10% | 成人敏感 |" in md
    assert "## 第二章 警示用语" in md
    # Ensure original document order is preserved (heading -> table -> heading 2)
    assert md.index("# 第一章 监管要点") < md.index("| OC-01") < md.index("## 第二章 警示用语")


async def test_parse_pdf_triggers_ocr_only_when_effective_chars_below_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakePageImage:
        def __init__(self) -> None:
            self.original = Image.new("RGB", (32, 32), color="white")

    class _FakePage:
        def __init__(self, text: str, tables: list[list[list[str | None]]] | None = None) -> None:
            self._text = text
            self._tables = tables or []

        def extract_text(self) -> str:
            return self._text

        def extract_tables(self) -> list[list[list[str | None]]]:
            return self._tables

        def to_image(self, resolution: int = 150) -> _FakePageImage:
            return _FakePageImage()

    rich_text = "牙膏常规功效宣称限定于清洁、防龋、抑制牙菌斑、抗牙本质敏感等类别。" * 3
    fake_pdf = SimpleNamespace(
        pages=[
            _FakePage(rich_text, tables=[[["项目", "标准"], ["儿童总氟量", "0.05%-0.11%"]]]),
            _FakePage("扫描页"),  # < 80 effective chars -> triggers OCR fallback
        ]
    )

    class _FakePdfContext:
        def __enter__(self) -> Any:
            return fake_pdf

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            return None

    monkeypatch.setattr(parser_mod.pdfplumber, "open", lambda _buf: _FakePdfContext())

    ocr_calls: list[tuple[int, int]] = []

    async def _fake_ocr(png_bytes: bytes, page_no: int) -> str:
        ocr_calls.append((page_no, len(png_bytes)))
        return "## 扫描页 OCR 标题\n\n儿童含氟牙膏须标注小金盾标志。"

    parsed = await parse_document(b"%PDF-1.4 fake", "regulation.pdf", ocr_fn=_fake_ocr)
    assert parsed.source_format == "pdf"
    assert parsed.page_count == 2
    assert len(parsed.pages) == 2

    # Page 1 should NOT invoke OCR
    assert parsed.pages[0].page_no == 1
    assert parsed.pages[0].ocr_used is False
    assert "| 儿童总氟量 | 0.05%-0.11% |" in parsed.pages[0].markdown

    # Page 2 SHOULD invoke OCR
    assert parsed.pages[1].page_no == 2
    assert parsed.pages[1].ocr_used is True
    assert "小金盾标志" in parsed.pages[1].markdown
    assert len(ocr_calls) == 1
    assert ocr_calls[0][0] == 2
    assert ocr_calls[0][1] > 0


async def test_parse_document_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        await parse_document(b"abc", "archive.zip")


def test_rows_to_markdown_table_escapes_pipes_and_newlines() -> None:
    md = rows_to_markdown_table([["列A", "列B"], ["值1|2", "行1\n行2"]])
    assert "| 列A | 列B |" in md
    assert "| 值1\\|2 | 行1 行2 |" in md
