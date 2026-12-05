# 项目初始化骨架与双模基础设施（Owning Note）

## 职责边界

覆盖 `agentic-rag-hub` 单仓初始结构、8 张 MySQL 8.4 核心表模型、双模 Qdrant/队列抽象、父子分块器、RRF 混合融合、Pydantic AI Agent 工具骨架、Eval 门禁计算模块以及韩国 2C4G Docker Compose + Nginx SSE 配置。

## 关键设计决策

- **本地零 Docker 降级模式（`APP_MODE=local`）**：Windows 本机直接用嵌入式 Qdrant 目录与进程内异步任务，避免本机装 Docker Desktop 占内存；云端 `APP_MODE=prod` 无缝切回独立 Qdrant + Redis + ARQ 容器。
- **复用香港 MySQL 8.4 逻辑分库**：使用 `rag_hub_dev` / `rag_hub_prod` / `rag_hub_test` 与已有项目完全隔离，继续通过分拆 `DB_*` + `URL.create()` + `cryptography` 保障连接安全。
- **脱敏通用的消费品合规演示集**：默认演示文档仅采用公开国家法规与脱敏通用个护 SKU 表格，不绑定任何具体企业名称。

## 已否决的替代方案

- **将多指标合并求总平均作为 Eval 门禁**：已否决，会掩盖单一指标严重退化；改为分指标独立阈值 + `min` 监控。
- **在 Nginx 默认开启 `proxy_buffering`**：已否决，会缓冲 SSE 流式响应导致前端假卡死，必须在 `/api/chat/stream` 显式关闭。

## 隐性不变量与踩坑记录

- 所有向量检索、BM25 检索与 Agent 工具必须强制携带 `kb_id` 过滤，严禁跨知识库越权召回。
