# Agentic RAG Hub

**可溯源的知识库问答与 RAG 评测平台** · 产品手册对比、法规检索与营销文案合规审查

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Pydantic AI](https://img.shields.io/badge/Pydantic%20AI-Agent-E92063)](https://ai.pydantic.dev/)
[![MySQL 8.4](https://img.shields.io/badge/MySQL-8.4%20LTS-4479A1?logo=mysql&logoColor=white)](https://www.mysql.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C)](https://qdrant.tech/)

用户问「三款牙膏哪款单支价格最高？」时，可以从回答中的 `[1]` 打开产品手册，逐行核对价格。遇到误拒答，还能从检索过程查看工具参数与重排分，再到评测中心比较两次实验的答案和裁判理由。

![知识问答界面，左侧切换会话，中间对比三款产品，右侧核对引用原表](docs/showcase/chat-1440.png)

[文档管理](docs/showcase/docs-1440.png) · [评测中心](docs/showcase/eval-1440.png) · [手机端问答](docs/showcase/chat-390.png) · [评测方法](docs/eval-methodology.md) · [浏览器回归脚本](scripts/browser_smoke.py)

> 截图来自浏览器回归测试，业务响应为模拟数据。下方实验结果来自仓库记录的 23 题历史评测。

### 一张表格为什么会导致误拒答？

第 15 题需要同时读取多行 SKU 数据。原来的分块方式拆开了表格，最高重排分只有 **0.2108**。保留完整表格后，得分升至 **0.3323**，仍低于 0.35 的拒答阈值。再保留章节标题后，得分达到 **0.3776**，系统恢复作答。

| 工程问题 | 实现与验证 |
| --- | --- |
| 如何保留表格语义？ | [结构感知分块](app/ingestion/chunker.py)保留标题与表格，再结合向量检索、BM25 和重排。 |
| 如何核对回答依据？ | [流式问答](app/api/chat.py)按轮次返回工具调用和引用，前端支持展开父块原文、查看首字耗时与总耗时。 |
| 如何发现平均值掩盖的错误？ | [独立门禁](app/eval/metrics.py)同时检查忠实度均值和最低值，评测页面按题目对齐两次实验。 |

从纯向量基线到修复后的混合检索，5 道库外问题的正确拒答数从 **0/5 提高到 5/5**，端到端 P95 延迟也从 **7.28 秒增加到 10.59 秒**。这组实验同时改变了检索策略和分块方式，结果仅代表该题集。

<details>
<summary>部署与运行环境</summary>

[![Redis](https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![ARQ](https://img.shields.io/badge/ARQ-Async%20Worker-2B5B84)](https://arq-docs.helpmanual.io/)
[![Nginx](https://img.shields.io/badge/Nginx-SSE%20Zero--Buffer-009639?logo=nginx&logoColor=white)](https://nginx.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Pandas](https://img.shields.io/badge/Pandas-Eval%20Metrics-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)

本地使用嵌入式 Qdrant 和进程内异步队列。生产环境通过 Docker Compose 编排 FastAPI、独立 Qdrant、Redis、ARQ Worker 和 Nginx，使用外部 MySQL 8.4 存储业务数据。

</details>

## 系统架构（端到端三闭环）

```mermaid
flowchart TB
    subgraph Ingestion["1. 多格式异步摄入与双索引构建"]
        U["上传 PDF / DOCX / MD (<= 20MB)"] --> API_UP["POST /api/kbs/{kb_id}/documents<br/>SHA-256 秒传去重"]
        API_UP --> Q["双模任务队列<br/>local: BackgroundTasks | prod: Redis + ARQ"]
        Q --> PARSE["结构感知解析<br/>pdfplumber + qwen-vl-ocr 扫描页兜底"]
        PARSE --> CHUNK["原子表格父子分块<br/>保留章节标题 + 页码 + 表头"]
        CHUNK --> MYSQL[("MySQL 8.4 LTS<br/>parent_chunks / child_chunks / bm25_tokens")]
        CHUNK --> EMB["百炼 text-embedding-v4<br/>(1024 维, 分批/重试)"]
        EMB --> QDRANT[("Qdrant<br/>local: ./data/qdrant | prod: Standalone")]
    end

    subgraph Online["2. 多轮 Agentic 混合检索与 SSE 问答"]
        USER["原生 HTML + Tailwind 工作台"] --> NGINX["Nginx<br/>/api/chat/stream 关闭 proxy_buffering"]
        NGINX --> CHAT["POST /api/chat/stream"]
        CHAT --> AGENT["Pydantic AI Agent (DeepSeek)<br/>search_knowledge_base / compare_documents / audit_marketing_copy"]
        AGENT --> HYB["双路混合检索 (强制 kb_id 租户隔离)<br/>Qdrant Top-20 + jieba BM25 Top-20 -> RRF"]
        HYB --> RERANK["百炼 gte-rerank-v2 Top-5<br/>分数 < 0.35 触发安全拒答"]
        RERANK --> PARENT["批量回溯 parent_chunks 原文 + 页码"]
        PARENT --> SSE["SSE 逐字推送 trace / citations / delta / done<br/>落库 chat_messages (TTFT / Tokens)"]
    end

    subgraph Eval["3. 离线 Eval 自动化评测与 A/B 门禁闭环"]
        GOLD["23 题 Golden Dataset<br/>含 5 道 should_refuse 拒答题"] --> RUNNER["EvalRunner A/B 对照<br/>dense_only vs hybrid_rerank"]
        RUNNER --> JUDGE["DeepSeek LLM-as-a-Judge<br/>Pydantic 校验 + 拒答引用护栏 + 中文 Reason"]
        JUDGE --> GATE["Pandas / NumPy 独立 5 项门禁<br/>Recall@5 / MRR / Faith(mean & min) / Relevance / P95"]
        GATE --> DASH["/eval 策略对比看板 & eval_runs 持久化"]
    end
```

---

## 真实评测与迭代案例（无虚构数据）

在默认演示知识库（`kb_id=1`，公开国家口腔护理合规法规 + 脱敏通用个护 SKU 手册）与 **23 道品牌中性评测题（含 5 道 `should_refuse: true` 应拒答题）** 上，采用真实百炼 `text-embedding-v4` / `gte-rerank-v2` 与 DeepSeek 完成受控 A/B 对照实验（独立门禁规则详见 [docs/eval-methodology.md](docs/eval-methodology.md)）：

| 指标 / 独立门禁 | 门禁阈值 | Run #1: `dense_only`<br/>（纯向量 Top-5 基线） | Run #2: `hybrid_rerank`<br/>（初版混合+重排） | Run #4: `hybrid_rerank`<br/>（原子表格 + 标题修复后） |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@5 (mean / min)** | `>= 0.85` | `1.0000` / `1.0000` (PASS) | `0.9565` / `0.0000` (PASS) | **`1.0000` / `1.0000`** (PASS) |
| **MRR (mean / min)** | `>= 0.75` | `1.0000` / `1.0000` (PASS) | `0.9565` / `0.0000` (PASS) | **`1.0000` / `1.0000`** (PASS) |
| **Faithfulness (mean / min)** | `>= 0.90` / `>= 0.60` | `0.8761` / `0.4000` (**FAIL**) | `1.0000` / `1.0000` (PASS) | **`1.0000` / `1.0000`** (PASS) |
| **Answer Relevance (mean / min)** | `>= 0.85` | `0.9543` / `0.4000` (PASS) | `0.9652` / `0.2000` (PASS) | **`0.9870` / `0.7000`** (PASS) |
| **Refusal Accuracy（5 道拒答题）** | 监控 | `0.0000`（0/5，全漏无关引用） | `1.0000`（5/5） | **`1.0000`（5/5，零幻觉引用）** |
| **Case #15 Top Rerank 分** | `>= 0.35` | N/A | `0.2108`（误拒答） | **`0.3776`（稳定命中）** |
| **TTFT P95 / Latency P95** | 监控 | `6530.8 ms` / `7281.4 ms` | `6662.1 ms` / `9209.4 ms` | `8151.4 ms` / `10591.8 ms` |
| **独立门禁总判定** | 5 项全过 | **FAIL** | **PASS** | **PASS** |

### 关键工程迭代：`min` 下限监控定位并消除 Markdown 表格误拒答

1. **基线暴露风险（Run #1 `dense_only`）**：缺少 Rerank 拒答阈值时，5 道知识库外问题（如“2026 Q3 海外工厂净利润”“OC-05 电动冲牙器续航”）全部返回 5 条无关文档引用，其中 4 题正文甚至输出 `[1]..[5]` 幻觉角标，被 `faithfulness_min >= 0.60` 门禁直接拦截（**FAIL**）。
2. **初版 `min` 监控捕获长尾误拒答（Run #2）**：启用 `hybrid_rerank` 后 5/5 应拒答题全部干净拒答，但单题 `min` 监控暴露出 **Case #15**（*“对比 OC-01、OC-02、OC-03 三款牙膏的规格克重与建议零售价，哪款单价最高？”*）被误拒答（`top_rerank=0.2108 < 0.35`、`Recall@5=0.0`）。
3. **根因定位与两步修复（Run #3 → Run #4）**：
   - 根因：原分块器按 `child_max_chars=260` 将 4 行 SKU Markdown 表格拦腰拆为 2 个半残子块，且剥离了章节标题 `## 一、核心 SKU 参数对比`。
   - **Step 1（原子表格保真）**：优化 [app/ingestion/chunker.py](app/ingestion/chunker.py)，当完整表格不超过 `parent_max_chars`（900 字）时作为单个原子子块保留；Case #15 重排分由 **`0.2108` → `0.3323`**（+57.6%）。
   - **Step 2（表格上下文标题保真）**：为表格子块保留顶部章节标题前缀（`## 一、核心 SKU 参数对比`）；在不放宽 `0.35` 拒答阈值的前提下，Case #15 重排分进一步升至 **`0.3776`**（同期 5 道应拒答题最高分仅 **`0.1358`**，正负样本分离度清晰），全量 23 题实现 **`Recall@5 = 1.0000`、`MRR = 1.0000`、`Faithfulness = 1.0000`、`Refusal Accuracy = 1.0000`**。

---

## 核心特性一览

- **多租户强隔离**：所有 MySQL 查询、Qdrant 过滤/删除、BM25 词法索引、Agent 工具调用与 Eval 查询均强制绑定 `kb_id`。
- **完整异步摄入状态机**：支持 `.md` / `.docx` / `.pdf`（单页有效文本 `< 80` 字自动转 PNG 走百炼 `qwen-vl-ocr` 兜底），按 `(kb_id, file_sha256)` 秒传去重，状态严格流转 `UPLOADED -> PARSING -> CHUNKING -> EMBEDDING -> INDEXED / FAILED`。
- **Pydantic AI 多轮工具调用与 SSE 溯源**：注册 `search_knowledge_base`、`compare_documents`、`audit_marketing_copy` 三工具，采用 `rag_agent.iter()` 节点流式编排，前端零打包器、零 `innerHTML` 防 XSS，支持点击 `[1]` 角标展开原文档名、页码与完整父块原文。
- **双模无缝切换**：`APP_MODE=local` 零 Docker 启动（嵌入式 `./data/qdrant` + 进程内异步任务）；`APP_MODE=prod` 切换为 `app + worker (ARQ) + redis + qdrant + nginx` 5 服务编排。

---

## 本地零 Docker 快速启动（Windows PowerShell 7 + `uv`）

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入香港 MySQL 8.4（DB_NAME=rag_hub_dev）、DeepSeek 与百炼 Key
uv sync
uv run alembic upgrade head
uv run python -m app.cli seed-demo
uv run uvicorn app.main:app --reload
```

打开浏览器访问：
- [知识问答](http://127.0.0.1:8000/) 支持新建知识库、切换会话、流式回答和逐轮溯源。点击回答中的 `[1]` 核对原文，点击「检索过程」查看工具参数与耗时。中断后可重新编辑问题，系统不会自动重发。
- [文档管理](http://127.0.0.1:8000/#documents) 提供上传、去重反馈、索引状态和删除操作。问答与文档管理共用当前会话。
- [评测中心](http://127.0.0.1:8000/eval) 按当前知识库选择历史实验。点击题目查看两组回答与裁判理由。「运行评测」会在确认后调用模型评测 v1 用例，可能产生费用。

在已安装 Edge 的环境中，可运行 `uv run --with playwright python -m scripts.browser_smoke` 检查六种视口下的页面与关键交互。浏览器读取 FastAPI 返回的模板及静态文件，业务接口使用测试数据，不访问数据库或模型服务。设置环境变量 `RAG_UI_OUTPUT` 为截图目录可保存桌面和手机截图。默认不加载外部 CDN，可设置 `RAG_UI_TAILWIND` 为本地 Tailwind CDN 脚本路径复测样式。
- 服务健康检查：`http://127.0.0.1:8000/health`

### 常用 CLI 与验证命令

```powershell
# 幂等导入演示知识库、2 篇文档与 23 道评测题
uv run python -m app.cli seed-demo

# 运行 A/B 策略离线评测并落库 eval_runs
uv run python -m app.cli run-eval --kb-id 1 --strategy dense_only
uv run python -m app.cli run-eval --kb-id 1 --strategy hybrid_rerank

# 完整代码质量与单元测试门禁（PowerShell 7）
uv run ruff check . && uv run ruff format --check . && uv run mypy app && uv run pytest -q
```

---

## 文档导航

- [docs/deployment.md](docs/deployment.md)：韩国 Azure 2C4G + `rag.thejobpolicy.dev` + 香港 MySQL 8.4 生产部署指南。
- [ARCHITECTURE.md](ARCHITECTURE.md)：双模架构、混合检索链路与 8 张核心表建模。
- [docs/eval-methodology.md](docs/eval-methodology.md)：RAG 独立指标体系与门禁设计规范。
- [CONTRIBUTING.md](CONTRIBUTING.md)：开发环境、编码约定与验证矩阵。
- [AGENTS.md](AGENTS.md)：AI 编程助手工程规范与子系统不变量。
- [.agents/notes/implemented/](.agents/notes/implemented/)：各核心子系统简体中文设计笔记（含被否决方案与踩坑记录）。
