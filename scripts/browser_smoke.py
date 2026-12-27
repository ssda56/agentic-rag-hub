"""Offline UI regression. Run from the repository root with Edge installed."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from app.main import app


def experiment(number):
    base = number == 1
    item = dict(
        case_id=15,
        question="哪款产品的单支价格最高？",
        model_answer="证据不足" if base else "OC-02 [1]",
        expected_answer="OC-02",
        expected_doc_ids=["手册"],
        retrieved_docs=["手册"],
        faithfulness=0.4 if base else 1,
        answer_relevance=1,
        mrr=1,
        recall_at_5=1,
        latency_ms=3820,
        ttft_ms=910,
        faithfulness_reason="裁判理由",
        should_refuse=False,
        top_rerank_score=None if base else 0.3776,
    )
    refusal = dict(
        item,
        case_id=22,
        question="未公开的利润是多少？",
        should_refuse=True,
        refusal_correct=not base,
    )
    metrics = {
        key: {"mean": 1, "min": 1, "p95": 3820}
        for key in [
            "recall_at_5",
            "mrr",
            "faithfulness",
            "answer_relevance",
            "latency_ms",
            "ttft_ms",
            "refusal_accuracy",
        ]
    }
    if base:
        metrics["faithfulness"] = {"mean": 0.4, "min": 0.4}
        metrics["refusal_accuracy"] = {"mean": 0}
    checks = {
        k: not base or not k.startswith("faithfulness")
        for k in ["recall_at_5", "mrr", "faithfulness_mean", "faithfulness_min", "answer_relevance"]
    }
    return dict(
        id=number,
        strategy_name="dense_only" if base else "hybrid_rerank",
        gate_passed=not base,
        strategy_config={"refusal_threshold": None if base else 0.35},
        metrics_summary={"checks": checks, "metrics": metrics},
        case_results=[item, refusal],
    )


def main():
    output = os.environ.get("RAG_UI_OUTPUT")
    kbs = [
        dict(id=1, name="口腔护理合规知识库", slug="oral-care-compliance-demo", document_count=1),
        dict(id=2, name="空白库", slug="empty", document_count=0),
    ]
    docs = [
        dict(
            id=1,
            filename="口腔护理产品手册.md",
            doc_type="product_manual",
            status="INDEXED",
            page_count=3,
        )
    ]
    sessions = [dict(id=1, title="产品价格对比")]
    runs = [experiment(2), experiment(1)]
    requests = []
    errors = []
    with TestClient(app) as client, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(3500)
        page.on("pageerror", lambda error: errors.append(str(error)))

        def handle(route):
            req = route.request
            url = urlsplit(req.url)
            path = url.path
            if url.hostname == "cdn.tailwindcss.com" and os.environ.get("RAG_UI_TAILWIND"):
                return route.fulfill(
                    path=os.environ["RAG_UI_TAILWIND"], content_type="text/javascript"
                )
            if url.hostname != "testserver":
                return route.fulfill(body="")
            if not path.startswith("/api/"):
                response = client.get(path)
                return route.fulfill(
                    body=response.content,
                    content_type=response.headers["content-type"],
                    status=response.status_code,
                )
            requests.append((req.method, path))
            if path == "/api/kbs":
                if req.method == "POST":
                    kbs.append(dict(req.post_data_json, id=3, document_count=0))
                    return route.fulfill(json=kbs[-1])
                return route.fulfill(json=kbs)
            if path.startswith("/api/kbs/2/") or path.startswith("/api/kbs/3/"):
                return route.fulfill(json=[])
            if path.endswith("/documents"):
                if req.method == "POST":
                    assert b"test.md" in req.post_data_buffer
                    return route.fulfill(
                        json=dict(document_id=1, status="INDEXED", deduplicated=True)
                    )
                return route.fulfill(json=docs)
            if req.method == "DELETE":
                docs.clear()
                return route.fulfill(json={"deleted": True})
            if path.endswith("/sessions"):
                if req.method == "POST":
                    sessions.insert(0, dict(id=2, title="新对话"))
                    return route.fulfill(json=sessions[0])
                return route.fulfill(json=sessions)
            if path.endswith("/messages"):
                assert url.query == "kb_id=1"
                if path.endswith("/2/messages"):
                    return route.fulfill(
                        json=[
                            {
                                "role": "assistant",
                                "content": "历史回答 [1]",
                                "citations": [
                                    dict(index=1, document_name="旧手册", snippet="历史摘要")
                                ],
                            }
                        ]
                    )
                return route.fulfill(json=[])
            if path.endswith("/stream"):
                payload = req.post_data_json
                assert payload["kb_id"] == 1
                question = payload["message"]
                trace = dict(
                    tool_name="compare_documents",
                    hit_count=3,
                    latency_ms=83,
                    arguments={"query": question},
                )
                cite = dict(
                    index=1,
                    document_name=docs[0]["filename"],
                    page_no=2,
                    section_title="产品规格",
                    rerank_score=0.3776,
                    parent_content=(
                        question + "\n原文 <img src=x onerror=alert(1)>"
                        if question == "第二次"
                        else "\n".join(
                            Path("data/demo_docs/generic_oral_care_skus.md")
                            .read_text(encoding="utf-8")
                            .splitlines()[4:9]
                        )
                    ),
                )
                answer = (
                    "单支价格最高的是 OC-02，售价为 34.90 元。[1]\n\n"
                    " | 产品 | 净含量 | 单价 |\n| --- | --- | --- |\n"
                    "| OC-01 | 120 g | 29.90 |\n| OC-02 | 140 g | 34.90 |\n| OC-03 | 60 g | 24.90 |"
                )
                events = [
                    ("trace", trace),
                    ("citations", dict(citations=[cite])),
                    ("delta", dict(delta=answer)),
                ]
                if question != "中断":
                    events.append(("done", dict(session_id=1, total_ms=2130, ttft_ms=420)))
                body = "".join(
                    f"event: {key}\ndata: {json.dumps(value)}\n\n" for key, value in events
                )
                return route.fulfill(content_type="text/event-stream", body=body)
            if path.endswith("/eval/cases"):
                return route.fulfill(json=[{}, {}])
            if path.endswith("/eval/runs"):
                assert req.method == "GET"
                return route.fulfill(json=runs)
            if path.startswith("/api/eval/runs/"):
                assert url.query == "kb_id=1"
                return route.fulfill(
                    json=next(r for r in runs if r["id"] == int(path.split("/")[-1]))
                )
            raise AssertionError(path)

        def widths(name):
            for width in [1440, 1280, 1024, 768, 390, 360]:
                page.set_viewport_size({"width": width, "height": 850})
                assert page.evaluate(
                    "document.documentElement.scrollWidth<=innerWidth && "
                    "document.querySelector('.shell').scrollWidth<="
                    "document.querySelector('.shell').clientWidth"
                ), (name, width)
                if name in {"welcome", "chat"}:
                    rect = page.locator("#send-btn").bounding_box()
                    assert rect["height"] >= 34 and 745 < rect["y"] < 820, (width, rect)
                if output and width in [1440, 390]:
                    page.screenshot(path=Path(output) / f"{name}-{width}.png")
            page.set_viewport_size({"width": 1440, "height": 900})

        page.route("**/*", handle)
        page.goto("http://testserver/", timeout=12000)
        loc = page.locator
        expect(loc(".samples button")).to_have_count(3)
        widths("welcome")
        page.click(".samples button")
        assert page.input_value("#chat-input")
        page.fill("#chat-input", "哪款产品的单支价格最高？")
        page.press("#chat-input", "Enter")
        page.click(".cite")
        expect(loc(".excerpt")).to_contain_text("温和去渍")
        expect(loc(".excerpt table")).to_have_count(1)
        expect(loc(".lead table")).to_have_count(1)
        page.click(".link")
        expect(loc("#full-source table")).to_be_visible()
        page.keyboard.press("Escape")
        widths("chat")
        page.set_viewport_size({"width": 390, "height": 850})
        page.click(".cite")
        expect(loc("#evidence-dialog")).to_be_visible()
        page.click("#traces")
        expect(loc("#evidence-body")).to_contain_text("compare_documents")
        page.keyboard.press("Escape")
        expect(loc(".cite")).to_be_focused()
        page.set_viewport_size({"width": 1440, "height": 900})
        page.fill("#chat-input", "第二次")
        page.click("#send-btn")
        loc(".cite").nth(1).click()
        expect(loc(".excerpt")).to_contain_text("第二次")
        expect(loc(".excerpt img")).to_have_count(0)
        loc(".cite").first.click()
        expect(loc(".excerpt")).to_contain_text("温和去渍")
        page.fill("#chat-input", "中断")
        page.press("#chat-input", "Enter")
        page.get_by_text("重新编辑").click()
        assert page.input_value("#chat-input") == "中断"
        assert requests.count(("POST", "/api/chat/stream")) == 3
        page.click("#new-session-btn")
        expect(loc(".history.sel").first).to_have_text("新对话")
        page.click(".cite")
        expect(loc(".excerpt")).to_have_text("历史摘要")
        page.click("#nav-1")
        expect(loc("#doc-list")).to_contain_text("可检索")
        widths("docs")
        page.set_input_files(
            "#file-input", dict(name="test.md", mimeType="text/markdown", buffer=b"test")
        )
        page.click("#upload-btn")
        expect(loc("#upload-feedback")).to_contain_text("已去重")
        page.once("dialog", lambda dialog: dialog.accept())
        page.get_by_text("删除", exact=True).click()
        expect(loc("#doc-list")).to_contain_text("尚未上传")
        page.click("#nav-2")
        expect(loc("#results tr")).to_have_count(2)
        widths("eval")
        page.click("#results button")
        expect(loc("#detail")).to_contain_text("裁判理由")
        page.keyboard.press("Escape")
        page.select_option("#filter", "changed")
        expect(loc("#results tr")).to_have_count(1)
        page.once("dialog", lambda d: d.dismiss())
        page.click("#run-eval-btn")
        runs[0]["case_results"].pop()
        page.click("#refresh-btn")
        expect(loc("#warning")).to_contain_text("不可直接比较")
        page.select_option("#filter", "missing")
        expect(loc("#results tr")).to_have_count(1)
        runs.pop()
        page.click("#refresh-btn")
        expect(loc("#compare-b")).to_be_disabled()
        expect(loc("#head-b")).to_be_hidden()
        page.select_option("#kb-select", "2")
        expect(loc("#report")).to_be_hidden()
        page.click("#nav-0")
        expect(loc("#kb-select")).to_have_value("2")
        page.click("#toggle-kb-form")
        page.fill("#kb-name-input", "新建库")
        page.fill("#kb-slug-input", "new")
        page.click("#new-kb-form button")
        expect(loc("#kb-select")).to_have_value("3")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
