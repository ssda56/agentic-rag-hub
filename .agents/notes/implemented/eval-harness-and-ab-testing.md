# 离线 Eval 自动化评测、LLM-as-a-Judge 与 A/B 对比看板（Owning Note）

## 职责边界

覆盖里程碑 3 的离线评测数据集、裁判模型、策略对照实验、评测 API/CLI 与 `/eval` 看板：

- **品牌中性黄金评测集**（`data/demo_docs/golden_eval_sample.jsonl`）：共 23 题（保留原 5 题 + 扩充 18 题），覆盖法规精确数值、SKU 表格多字段对比、电商违禁词合规审校、跨文档多条件综合问答及 5 道 `should_refuse: true` 应拒答题；由 `seed-demo` 幂等同步至 `eval_cases`。
- **LLM-as-a-Judge 裁判器**（`app/eval/judge.py`）：调用 DeepSeek OpenAI 兼容接口（`temperature=0` + `response_format=json_object`），通过 Pydantic v2 `JudgeScore` 严格校验 `faithfulness`（0–1 + 简体中文 `reason`）与 `answer_relevance`（0–1 + 简体中文 `reason`）；针对 `should_refuse=true` 题目启用专属拒答裁判 Prompt 与确定性引用护栏，防止口头拒答却附带无关引用角标漏网。
- **A/B 策略实验运行器与指标聚合**（`app/eval/runner.py`、`app/eval/metrics.py`）：内置 `dense_only`（纯 Qdrant 向量 Top-5，关闭 BM25/Rerank/父块扩展/拒答门禁）与 `hybrid_rerank`（Qdrant Top-20 + `jieba` BM25 Top-20 + RRF + `gte-rerank-v2` Top-5 + 父块扩展 + `0.35` 拒答阈值）两种受控对照策略，统一使用流式 DeepSeek 回答生成器采集真实 TTFT 与总延迟，复用 `summarize_eval_cases` 计算 5 项独立门禁（`Recall@5 >= 0.85`、`MRR >= 0.75`、`Faithfulness mean >= 0.90`、`Faithfulness min >= 0.60`、`Answer Relevance >= 0.85`）并持久化至 `eval_runs`。
- **评测 API、CLI 与 `/eval` 看板**（`app/api/eval.py`、`app/cli.py`、`web/templates/eval.html`）：提供 `GET/POST /api/kbs/{kb_id}/eval/cases`、`POST/GET /api/kbs/{kb_id}/eval/runs`、`GET /api/eval/runs/{run_id}`、`uv run python -m app.cli run-eval --kb-id <id> --strategy <dense_only|hybrid_rerank>` 及无打包器、零 `innerHTML` 的 `/eval` 策略对比看板（与 `/` 共用导航）。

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

## 真实 A/B 回归案例：通过 `min` 门禁定位并消除 Markdown 表格误拒答

在 `kb_id=1`（23 题黄金评测集，含 5 道 `should_refuse: true` 应拒答题）上通过 `min` 下限监控完成了一次完整的“基线暴露缺陷 → 根因定位 → 分块修复 → 回归闭环”实验：

1. **基线（Run #1 `dense_only`）**：因缺少 Rerank 拒答门禁，5 道应拒答题全部泄露 5 条无关引用（4 题正文输出幻觉角标 `[1]..[5]`），`Faithfulness mean=0.8761`、`min=0.4000`、`Refusal Accuracy=0.0000`，独立门禁 **FAIL**。
2. **初版优化（Run #2 `hybrid_rerank`）**：开启混合检索 + `gte-rerank-v2` + `0.35` 拒答阈值后，5 道应拒答题全部干净拒答（`Faithfulness min=1.0000`、`Refusal Accuracy=1.0000`），总门禁 **PASS**；但 `min` 监控暴露出 **Case #15**（对比 OC-01/OC-02/OC-03 克重与建议零售价）被误拒答（`top_rerank=0.2108 < 0.35`、`Recall@5=0.0`、`Answer Relevance=0.20`）。
3. **根因与两步验证**：原分块器按 `child_max_chars=260` 将 4 行 SKU 表格拆成 2 个半残子块，且剥离了章节标题 `## 一、核心 SKU 参数对比`。
   - 仅保持表格原子化（`<= parent_max_chars` 不拆行）：Case #15 重排分从 `0.2108` 提升至 `0.3323`（+57.6%，Run #3），仍略低于 `0.35`。
   - 为原子表格子块保留顶部章节标题上下文（`## 一、核心 SKU 参数对比\n| SKU...`）：在不放宽 `0.35` 安全拒答阈值的前提下，Case #15 重排分跃升至 **`0.3776`**（所有 5 道应拒答题最高分仍仅 `0.1358`），误拒答彻底清零（Run #4）。

| 指标 / 独立门禁 | 阈值 | Run #1 `dense_only` | Run #2 `hybrid_rerank`（修复前） | Run #4 `hybrid_rerank`（原子表格+标题修复后） |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@5 (mean / min)** | `>= 0.85` | `1.0000` / `1.0000` | `0.9565` / `0.0000` | **`1.0000` / `1.0000`** |
| **MRR (mean / min)** | `>= 0.75` | `1.0000` / `1.0000` | `0.9565` / `0.0000` | **`1.0000` / `1.0000`** |
| **Faithfulness (mean / min)** | `>= 0.90` / `>= 0.60` | `0.8761` / `0.4000` (FAIL) | `1.0000` / `1.0000` (PASS) | **`1.0000` / `1.0000`** (PASS) |
| **Answer Relevance (mean / min)** | `>= 0.85` | `0.9543` / `0.4000` | `0.9652` / `0.2000` | **`0.9870` / `0.7000`** |
| **Refusal Accuracy (5 题)** | 监控 | `0.0000` (0/5) | `1.0000` (5/5) | **`1.0000` (5/5)** |
| **Case #15 Top Rerank** | `>= 0.35` | N/A | `0.2108`（误拒答） | **`0.3776`（命中）** |
| **TTFT P95 / Latency P95** | 监控 | `6530.8 ms` / `7281.4 ms` | `6662.1 ms` / `9209.4 ms` | `8151.4 ms` / `10591.8 ms` |
| **独立门禁总判定** | 5 项全过 | **FAIL** | **PASS** | **PASS** |

## 评测中心的比较约束

- `web/static/evaluation.js` 使用带知识库参数的详情接口，按题目 ID、问题与参考字段匹配，只有题集及版本一致时展示整体差值。单次运行只展示一列，未匹配题目单列。
- 门禁结果直接读取服务端的独立检查值。拒答正误变化仅适用于两个结果都包含明确判定的题，禁止以均值门槛推导单题通过状态。重排分与拒答阈值来自各自实验记录，不能套用演示库固定值。
