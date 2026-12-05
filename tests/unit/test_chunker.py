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
