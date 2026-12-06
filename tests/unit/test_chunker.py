from pathlib import Path

from app.ingestion.chunker import compute_file_sha256, split_markdown_parent_child


def test_split_markdown_parent_child_preserves_headings() -> None:
    md = (
        "# 第一章 总则\n\n"
        + ("合规条款内容。" * 45)
        + "\n\n## 第二章 标识\n\n儿童牙膏须标注小金盾。"
    )
    bundles = split_markdown_parent_child(md, parent_max_chars=400, child_max_chars=120)
    assert len(bundles) >= 2
    assert bundles[0].section_title == "第一章 总则"
    assert len(bundles[0].child_texts) >= 2
    assert bundles[-1].section_title == "第二章 标识"


def test_compute_file_sha256_is_deterministic() -> None:
    assert compute_file_sha256(b"hello") == compute_file_sha256(b"hello")


def test_atomic_markdown_table_preserved_as_single_child_chunk() -> None:
    sku_md = Path("data/demo_docs/generic_oral_care_skus.md").read_text(encoding="utf-8")
    bundles = split_markdown_parent_child(sku_md, parent_max_chars=900, child_max_chars=260)

    table_bundle = next(b for b in bundles if "核心 SKU 参数对比" in b.section_title)
    assert len(table_bundle.parent_text) > 260
    assert len(table_bundle.parent_text) <= 900
    assert len(table_bundle.child_texts) == 1
    atomic_table = table_bundle.child_texts[0]
    assert "## 一、核心 SKU 参数对比" in atomic_table
    for sku in ("OC-01", "OC-02", "OC-03", "OC-04"):
        assert sku in atomic_table


def test_oversized_markdown_table_splits_by_rows_with_header() -> None:
    header = "| SKU | 产品名称 | 说明 |\n| :--- | :--- | :--- |"
    rows = [
        f"| OC-{i:02d} | 口腔护理产品{i} | 常规护龈防龋参数描述说明内容 |" for i in range(1, 16)
    ]
    md = "## 大型参数表\n\n" + "\n".join([header, *rows])

    bundles = split_markdown_parent_child(md, parent_max_chars=300, child_max_chars=120)
    assert len(bundles) == 1
    assert len(bundles[0].child_texts) >= 2
    for child in bundles[0].child_texts:
        assert child.startswith("## 大型参数表\n| SKU | 产品名称 | 说明 |\n| :--- | :--- | :--- |")


def test_mixed_prose_and_atomic_table_keeps_sliding_window_for_prose() -> None:
    long_prose = "牙膏功效宣称应当有充分科学依据并按规定开展功效评价。" * 12
    table = (
        "| SKU | 规格 | 零售价 |\n"
        "| :--- | :--- | :--- |\n"
        "| OC-01 | 120g | 29.9 元 |\n"
        "| OC-02 | 140g | 34.9 元 |\n"
        "| OC-03 | 60g | 24.9 元 |"
    )
    md = f"## 综合章节\n\n{long_prose}\n\n{table}"
    bundles = split_markdown_parent_child(md, parent_max_chars=900, child_max_chars=160)
    assert len(bundles) == 1
    # Long prose splits into >= 2 sliding-window chunks; table remains 1 atomic chunk
    assert len(bundles[0].child_texts) >= 3
    table_children = [c for c in bundles[0].child_texts if "| SKU |" in c]
    assert len(table_children) == 1
    assert "## 综合章节" in table_children[0]
    assert "OC-01" in table_children[0] and "OC-03" in table_children[0]
