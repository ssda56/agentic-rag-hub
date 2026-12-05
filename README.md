# agentic-rag-hub

通用多租户 **Agentic RAG 知识库与自动化评测平台**。采用 FastAPI + Pydantic AI + Redis/ARQ + Qdrant + MySQL 8.4 + Nginx，支持多格式文档异步入库（父子分块）、BM25 + 向量混合检索与 Rerank 重排、多轮 Function Calling 工具调用、SSE 引用溯源流式输出，以及基于 Golden Dataset 的 A/B 策略自动化评测门禁。

## 本地零 Docker 快速启动（Windows PowerShell 7 + `uv`）

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入香港 MySQL 8.4（DB_NAME=rag_hub_dev）、DeepSeek 与百炼 Key
uv sync
uv run pytest -q
uv run uvicorn app.main:app --reload
```

访问 `http://127.0.0.1:8000` 打开工作台，访问 `http://127.0.0.1:8000/health` 检查运行模式与服务状态。

## 文档导航

- [AGENTS.md](AGENTS.md)：AI 编程助手常驻规范与子系统约束。
- [ARCHITECTURE.md](ARCHITECTURE.md)：双模架构、混合存储建模与 2C4G 部署设计。
- [CONTRIBUTING.md](CONTRIBUTING.md)：开发环境与验证矩阵。
- [docs/eval-methodology.md](docs/eval-methodology.md)：RAG 评测指标体系与独立门禁规则。
