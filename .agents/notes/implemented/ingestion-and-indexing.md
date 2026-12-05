# 多格式异步文档摄入与 Qdrant/BM25 双写入库（Owning Note）

## 职责边界

覆盖里程碑 1 的端到端文档摄入与索引构建链路：

- **多格式结构感知解析**（`app/ingestion/parser.py`）：解析 `.md`、`.docx`（按原始文档顺序交错提取标题、段落与 Markdown 表格）、`.pdf`（`pdfplumber` 逐页提取文本与表格，单页有效字符 `< 80` 时转 PNG Data URL 走百炼 `qwen-vl-ocr` 兜底），保留页码与章节标题。
- **页码感知父子分块**（`app/ingestion/chunker.py`）：在保留 `split_markdown_parent_child` 兼容性的基础上新增 `split_pages_parent_child`，跨页续接章节标题并保护 Markdown 表格表头完整性。
- **百炼 Embedding 客户端**（`app/retrieval/embedder.py`）：基于 OpenAI 兼容协议调用百炼 `text-embedding-v4`，内置每批上限 10 条、超时、并发信号量与指数退避重试，并强校验输出维度等于 `EMBEDDING_DIMENSION`。
- **异步摄入流水线与双模执行**（`app/ingestion/pipeline.py`、`app/ingestion/queue.py`、`app/worker.py`）：严格推进 `UPLOADED -> PARSING -> CHUNKING -> EMBEDDING -> INDEXED`（失败写入 `FAILED` 与 `error_message`）；父块写 `parent_chunks`，子块与 `jieba` 分词写 `child_chunks`，向量及租户 Payload（`kb_id`, `document_id`, `parent_id`, `doc_type`, `page_no`, `section_title`）写入 Qdrant；`APP_MODE=local` 通过 FastAPI `BackgroundTasks` 进程内异步执行，`APP_MODE=prod` 投递 Redis/ARQ `process_document_job`。
- **知识库/文档管理 API 与演示导入 CLI**（`app/api/kbs.py`、`app/api/schemas.py`、`app/cli.py`）：实现 `POST/GET /api/kbs`、`POST/GET/DELETE /api/kbs/{kb_id}/documents`（单文件 `<= 20MB`、`(kb_id, file_sha256)` 秒传去重、删除同步清理 MySQL/Qdrant/原始文件）及幂等演示导入命令 `uv run python -m app.cli seed-demo`。

## 关键设计决策

- **确定性本地文件落盘路径**：在不新增 `documents` 表字段的前提下，将上传原文件按 `data/uploads/kb_{kb_id}/{document_id}{ext}` 落盘，既隔离租户又保证 API、本地后台任务、ARQ Worker 与 `seed-demo` 均能无歧义定位文件；删除文档时同步清理原文件。
- **本地嵌入式 Qdrant 客户端进程级缓存**：`APP_MODE=local` 下 `QdrantClient(path=./data/qdrant)` 使用 `portalocker` 文件锁，重复实例化会触发锁冲突；因此在 `app/retrieval/vector_store.py` 维护进程级缓存并在 FastAPI `lifespan` / Worker `on_shutdown` / CLI `finally` 中统一释放。
- **百炼 Embedding 批大小上限设为 10**：百炼 DashScope OpenAI 兼容接口对 `text-embedding-v4` 单次请求批量上限为 10 条，强制 `batch_size <= 10` 并配合 `asyncio.Semaphore` 并发控制，避免线上 400 参数错误与限流抖动。
- **单测零外部依赖**：单元测试通过 `sqlite://` 内存库（编译适配 `BIGINT`/`MEDIUMTEXT` 并启用 `PRAGMA foreign_keys=ON`）与 `QdrantClient(":memory:")` 验证真实 SQL、级联删除、租户隔离和 FastAPI 路由，外部 Embedding/OCR API 全部 Mock。

## 已否决的替代方案

- **在 `POST /api/kbs/{kb_id}/documents` 内同步阻塞等待解析与 Embedding 完成**：已否决，大 PDF 或 OCR 场景会导致请求超时；改为 `APP_MODE=local` 挂入 `BackgroundTasks`、`APP_MODE=prod` 投递 ARQ，接口秒回 `document_id` 与 `job_id`。
- **使用 `python-docx` 分别遍历 `doc.paragraphs` 与 `doc.tables`**：已否决，会破坏正文标题与表格的上下文顺序；改为遍历 `doc.element.body.iterchildren()` 保持原始文档结构顺序。
- **仅删除 MySQL `documents` 记录而惰性过滤 Qdrant 孤儿向量**：已否决，会产生脏召回与存储泄漏；`DELETE /api/kbs/{kb_id}/documents/{doc_id}` 强制先按 `(kb_id, document_id)` 删除 Qdrant 向量点，再级联删除 MySQL 记录。

## 隐性不变量与踩坑记录

- **严格租户隔离**：Qdrant 写入、检索过滤、计数与删除均强制携带 `kb_id`；`DELETE /api/kbs/{kb_id}/documents/{doc_id}` 必须以 `(id, kb_id)` 联合查询，禁止跨知识库越权删除。
- **MySQL 8.4 Alembic 回滚坑**：MySQL 8.4 InnoDB 不允许在 `DROP TABLE` 之前 `DROP INDEX` 删除被外键依赖的复合索引（Error 1553）；建表迁移的 `downgrade()` 应直接按外键逆序 `op.drop_table(...)`。
- **本地 Qdrant 目录与 MySQL 状态自愈**：`seed-demo` 若发现 MySQL 中演示文档已为 `INDEXED` 但本地 `./data/qdrant` 中对应 `(kb_id, document_id)` 向量点数为 0（例如本地重建了 `data/qdrant` 目录），会自动重新触发 `process_document` 补齐向量，保证双索引一致。
