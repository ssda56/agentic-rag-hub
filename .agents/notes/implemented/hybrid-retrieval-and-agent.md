# 混合检索重排、Pydantic AI 多轮 Agent 与 SSE 工作台（Owning Note）

## 职责边界

覆盖里程碑 2 的在线检索、工具调用编排、流式响应与前端交互链路：

- **百炼 Rerank 客户端**（`app/retrieval/reranker.py`）：对接百炼 `gte-rerank` 接口，内置超时、并发信号量与指数退避重试；服务异常或缺失密钥时记录结构化告警并优雅降级回退至 RRF 排序。
- **双路混合检索引擎**（`app/retrieval/search.py`、`app/retrieval/vector_store.py`）：强制携带 `kb_id`（及可选 `doc_type`、`document_ids`）隔离过滤，并行执行 Qdrant 稠密检索（Top-20）与 MySQL `child_chunks.bm25_tokens` 词法 BM25 检索（Top-20），经 RRF 融合 -> Rerank 精排 Top-5 -> 按 `parent_id` 去重批量回溯 `parent_chunks` 与 `documents`；当最高 Rerank 分数 `< RERANK_REFUSAL_THRESHOLD`（默认 `0.35`）时置 `should_refuse=True`。
- **Pydantic AI 多轮 Agent**（`app/agent/rag_agent.py`、`app/agent/schemas.py`）：动态接入 `.env` 中的 DeepSeek OpenAI 兼容模型，注入租户强类型 `AgentDeps(kb_id, session_id)`，注册 `search_knowledge_base`、`compare_documents`、`audit_marketing_copy` 三个工具，追踪每次工具调用的 `tool_traces` 与稳定去重的 `[1]`/`[2]` 引用编号，触发拒答阈值时强制拒绝编造。
- **会话与 SSE 流式接口**（`app/api/chat.py`、`app/api/schemas.py`）：提供 `POST/GET /api/kbs/{kb_id}/sessions`、`GET /api/sessions/{session_id}/messages`、`POST /api/chat/stream`（`text/event-stream` + `X-Accel-Buffering: no`，按 `trace` / `citations` / `delta` / `done` 推送），并将用户与助手消息（含 `citations`、`tool_traces`、`ttft_ms`、`total_ms`、`token_usage`）完整落库 `chat_messages`。
- **原生 HTML + Tailwind CSS 工作台**（`web/templates/index.html`）：无打包器、无未转义 `innerHTML`，支持顶部切换知识库、文档管理视图及会话导航，中间 SSE 逐字流式渲染、点击 `[1]` 角标展开原文档名/页码/父块原文以及折叠查看 `tool_traces` 与 TTFT。

## 关键设计决策

- **Rerank 降级与拒答阈值解耦**：仅当 Rerank 正常返回有效打分且 `top_rerank_score < RERANK_REFUSAL_THRESHOLD` 时触发分数拒答；若 Rerank 服务临时不可用触发降级（`rerank_degraded=True`），则回退至 RRF 顺序（仅在零命中时拒答），避免外部精排抖动引发误拒答。
- **DeepSeek 模型运行时惰性构造**：`create_deepseek_model()` 在请求执行阶段构造模型实例，不把 API Key 校验绑定在模块导入期，既保证无密钥环境可正常跑全量单元测试，又便于通过 FastAPI `Depends` 注入 `FunctionModel` 进行端到端 SSE 测试。
- **SSE 异步生成器独立落库会话**：在 `StreamingResponse` 生成器内部通过 `session_factory()` 打开独立事务持久化助手消息，避免外层请求级 `Depends(get_db)` 生命周期提前结束导致落库失败。
- **前端纯 DOM 节点构建**：使用 `document.createElement` + `textContent` 解析 `[n]` 引用角标与渲染消息、文档名及报错信息，彻底杜绝文档内容或模型输出注入 XSS。

## 已否决的替代方案

- **使用 `qdrant-client` 旧版 `.search()` 方法**：已否决，`qdrant-client 1.20.0` 已移除旧版 `.search()`；统一采用 `client.query_points(..., query_filter=...)`。
- **将所有召回片段直接拼进 System Prompt 而不走 Function Calling**：已否决，无法区分常规问答、多文档对比与营销合规审查三种意图，且缺少可观测的 `tool_traces` 审计轨迹。
- **前端使用 `marked.js` + `innerHTML` 渲染回答**：已否决，存在未转义 HTML 注入风险且违背无未转义 `innerHTML` 安全红线。

## 隐性不变量与踩坑记录

- **双路检索均须租户校验**：除了 Qdrant 的 `kb_id` 过滤条件外，稠密召回点 ID 还会通过当前 `kb_id` 的 MySQL `child_chunks` 字典交叉过滤，双重防止跨租户越权召回。
- **`pydantic-ai 2.79.0` 与 DeepSeek 前置过渡语坑**：DeepSeek 会在发起工具调用的同一轮输出简短过渡语（如“我先检索知识库…”），`agent.run_stream()` 会将其误判为最终输出并提前结束流；改为 `rag_agent.iter()` 逐节点驱动（`is_model_request_node` + `is_call_tools_node`），首轮存在工具调用时缓冲丢弃过渡语，工具执行完毕立即推送 `trace`/`citations`，并在最终回答轮实时流式推送 `delta`。
- **百炼 `gte-rerank` v1 403 权限回退**：部分百炼账号对 `gte-rerank`（v1）返回 `403 AccessDenied` 而对 `gte-rerank-v2` 返回 200；`BailianReranker` 遇到 `gte-rerank` 的 403 时自动切换至 `gte-rerank-v2` 并复用当前实例配置，兼顾 `.env` 兼容性与零浪费重试。
- **单轮多工具引用编号稳定性**：`AgentDeps` 维护 `_parent_to_index` 映射，同一父块在单轮多次工具调用中被命中时复用同一 `[n]` 编号，确保文本角标与前端溯源卡片严格一致。

## 前端问答与文档管理

- 模板复用已有静态文件挂载，`workspace.js` 管理会话与文档轮询，`messages.js` 解析流事件与渲染证据。用同页哈希切换文档视图，确保不销毁正在读取的流。按知识库和请求序号丢弃过期文档响应。
- 同轮引用通过消息对象与编号定位，流式阶段暂用文本，完成后只增强可识别的管道表格。证据展开后保留原始父块信息，缺失时回退到摘要。
- 拒绝遇到断流自动重发 POST，服务端可能已落库。避免重复计费和重复消息。窄屏使用原生模态框，关闭后将焦点交回触发按钮。
