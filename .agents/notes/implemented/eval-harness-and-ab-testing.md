# 离线 Eval 自动化评测、LLM-as-a-Judge 与 A/B 对比看板（Owning Note）

## 职责边界

覆盖里程碑 3 的离线评测数据集、裁判模型、策略对照实验、评测 API/CLI 与 `/eval` 看板：

- **品牌中性黄金评测集**（`data/demo_docs/golden_eval_sample.jsonl`）：共 23 题（保留原 5 题 + 扩充 18 题），覆盖法规精确数值、SKU 表格多字段对比、电商违禁词合规审校、跨文档多条件综合问答及 5 道 `should_refuse: true` 应拒答题；由 `seed-demo` 幂等同步至 `eval_cases`。
- **LLM-as-a-Judge 裁判器**（`app/eval/judge.py`）：调用 DeepSeek OpenAI 兼容接口（`temperature=0` + `response_format=json_object`），通过 Pydantic v2 `JudgeScore` 严格校验 `faithfulness`（0–1 + 简体中文 `reason`）与 `answer_relevance`（0–1 + 简体中文 `reason`）；针对 `should_refuse=true` 题目启用专属拒答裁判 Prompt 与确定性引用护栏，防止口头拒答却附带无关引用角标漏网。
- **A/B 策略实验运行器与指标聚合**（`app/eval/runner.py`、`app/eval/metrics.py`）：内置 `dense_only`（纯 Qdrant 向量 Top-5，关闭 BM25/Rerank/父块扩展/拒答门禁）与 `hybrid_rerank`（Qdrant Top-20 + `jieba` BM25 Top-20 + RRF + `gte-rerank-v2` Top-5 + 父块扩展 + `0.35` 拒答阈值）两种受控对照策略，统一使用流式 DeepSeek 回答生成器采集真实 TTFT 与总延迟，复用 `summarize_eval_cases` 计算 5 项独立门禁（`Recall@5 >= 0.85`、`MRR >= 0.75`、`Faithfulness mean >= 0.90`、`Faithfulness min >= 0.60`、`Answer Relevance >= 0.85`）并持久化至 `eval_runs`。
- **评测 API、CLI 与 `/eval` 看板**（`app/api/eval.py`、`app/cli.py`、`web/templates/eval.html`）：提供 `GET/POST /api/kbs/{kb_id}/eval/cases`、`POST/GET /api/kbs/{kb_id}/eval/runs`、`GET /api/eval/runs/{run_id}`、`uv run python -m app.cli run-eval --kb-id <id> --strategy <dense_only|hybrid_rerank>` 及无打包器、零 `innerHTML` 的 `/eval` 策略对比看板（与 `/` 顶部互通导航）。

## 关键设计决策

- **受控 A/B 变量隔离**：`dense_only` 与 `hybrid_rerank` 共用完全一致的流式回答生成器、温度参数（`0.0`）与 DeepSeek 裁判器，仅改变检索/重排/父块扩展/拒答门禁管线，确保指标差值真实归因于检索架构而非提示词漂移。
- **应拒答题的确定性护栏**：即使大模型在 `dense_only` 无拒答门禁下口头回复“未提及”，若系统仍向前端返回了无关文档引用（`citation_count > 0`）或在正文中输出 `[1]` 等幻觉角标，护栏会将其 `faithfulness` 上限钳制（`<= 0.55` / `<= 0.40`）并标记 `refusal_correct=False`，真实暴露基线缺少 Rerank 拒答门禁的缺陷。
- **独立门禁 + `min` 下限监控**：严禁将不相关指标求总平均；通过 `faithfulness_min >= 0.60` 保证单道严重幻觉或漏拒答题无法藏匿在高均值背后。

## 已否决的替代方案

- **在 `EvalRunner` 中直接复用 `rag_agent` 跑 `dense_only`**：已否决，`rag_agent` 强绑定混合检索与 3 个业务工具，无法剥离 BM25/Rerank/父块扩展构建纯粹的 `dense_only` 基线。
- **将 `should_refuse=true` 题目的检索得分直接记 0 拉低 Recall@5**：已否决，应拒答题 `expected_doc_ids=[]` 本就不应召回文档，检验重点在于拒答准确性与无幻觉引用（由 `faithfulness`、`answer_relevance` 与 `refusal_accuracy` 独立衡量）。

## 隐性不变量与踩坑记录

- **`seed-demo` 幂等扩充依赖 `(kb_id, dataset_version, question)` 去重**：扩充 `golden_eval_sample.jsonl` 时保留既有 5 条原题文本不变，重复运行 `seed-demo` 仅增量写入新增题目，不产生重复用例。
- **所有评测查询与运行详情接口均须租户隔离**：`GET /api/eval/runs/{run_id}` 支持按 `kb_id` 校验归属，`EvalRunner` 两条策略路径均强制携带 `kb_id` 过滤 Qdrant 与 MySQL。
