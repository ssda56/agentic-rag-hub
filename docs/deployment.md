# 生产环境部署指南（Korea Azure 2C4G + Hong Kong MySQL 8.4 LTS）

本文档说明如何将 `agentic-rag-hub` 以 5 服务 Docker Compose 架构部署到 **韩国 Azure 2C4G（Ubuntu 22.04/24.04）**，绑定二级域名 `rag.thejobpolicy.dev`，并连接独立的 **香港托管 MySQL 8.4 LTS（`rag_hub_prod`）**。

> [!IMPORTANT]
> 生产编排（[deploy/docker-compose.yml](../deploy/docker-compose.yml)）**不包含任何本地 MySQL 容器**，由 `app`、`worker`（ARQ）、`redis`、`qdrant`、`nginx` 组成 5 服务编排，以适配 2C4G 内存预算并复用香港 MySQL 8.4 LTS。

## 1. 服务器前置准备与域名解析

1. **DNS 解析**：在域名服务商处为 `rag.thejobpolicy.dev` 添加 `A` 记录，指向韩国 Azure 2C4G 公网 IP。
2. **防火墙 / NSG 放行**：在 Azure 网络安全组（NSG）放行 TCP `80`（HTTP）与 `443`（HTTPS），不要对外暴露 `8000`、`6333` 或 `6379` 端口。
3. **安装 Docker 与 Compose 插件**（Ubuntu）：

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
# 重新登录终端后验证
docker --version && docker compose version
```

4. **配置 2G Swap（推荐，保护 2C4G 宿主机构建期不 OOM）**：

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 2. 拉取代码并配置生产 `.env`

```bash
git clone https://github.com/<your-github-username>/agentic-rag-hub.git
cd agentic-rag-hub
cp .env.example .env
chmod 600 .env
nano .env
```

确认生产 `.env` 关键配置项（将占位符替换为真实值，严禁提交 `.env` 至 Git）：

```dotenv
APP_MODE=prod
APP_ENV=production
APP_HOST=0.0.0.0
APP_PORT=8000
APP_DOMAIN=rag.thejobpolicy.dev

# 香港托管 MySQL 8.4 LTS（生产逻辑库 rag_hub_prod）
DB_HOST=your-hk-mysql-host
DB_PORT=63081
DB_USER=your-mysql-user
DB_PASSWORD=replace-with-strong-password
DB_NAME=rag_hub_prod
DB_USE_SSL=false

# 容器内网服务地址
QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION=rag_child_chunks
EMBEDDING_DIMENSION=1024
REDIS_URL=redis://redis:6379/0

# DeepSeek LLM（问答生成与 Eval 裁判）
DEEPSEEK_BASE_URL=https://tokenrhythm.studio/v1
DEEPSEEK_API_KEY=replace-with-deepseek-key
DEEPSEEK_MODEL=deepseek-v4.1-flash-1017
DEEPSEEK_TIMEOUT_SECONDS=60

# 阿里云百炼（Embedding / Rerank v2 / OCR）
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=replace-with-bailian-key
EMBEDDING_MODEL=text-embedding-v4
RERANK_BASE_URL=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
RERANK_API_KEY=replace-with-bailian-key
RERANK_MODEL=gte-rerank-v2
VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
VLM_API_KEY=replace-with-bailian-key
VLM_MODEL=qwen-vl-ocr

RERANK_REFUSAL_THRESHOLD=0.35
RRF_K=60
```

> [!NOTE]
> 确保香港 MySQL 8.4 LTS 已提前执行过 [scripts/init_mysql_databases.sql](../scripts/init_mysql_databases.sql) 创建 `rag_hub_prod` 逻辑库，且白名单已放行韩国 Azure 服务器公网 IP。

## 3. 构建并启动 5 服务编排

```bash
cd deploy
docker compose up -d --build
docker compose ps
```

预期 5 个容器全部处于 `Up` 状态：
- `agentic-rag-app`（FastAPI + Uvicorn 2 workers，挂载共享卷 `uploads_data:/app/data/uploads`）
- `agentic-rag-worker`（ARQ 异步文档摄入 Worker，挂载共享卷 `uploads_data:/app/data/uploads`）
- `agentic-rag-redis`（Redis 7，`--maxmemory 192mb`）
- `agentic-rag-qdrant`（独立 Qdrant，持久化卷 `qdrant_data:/qdrant/storage`）
- `agentic-rag-nginx`（Nginx 1.27，监听 80 端口，SSE 路由关闭代理缓冲与 gzip）

## 4. 数据库迁移与演示知识库初始化

在 `app` 容器内执行首版 8 表建表迁移与幂等演示数据导入：

```bash
# 1. 在 rag_hub_prod 上建表
docker compose exec app uv run alembic upgrade head

# 2. 幂等导入默认演示知识库、2 篇演示文档（真实 Embedding + Qdrant）与 23 道黄金评测用例
docker compose exec app uv run python -m app.cli seed-demo

# 3.（可选）在生产库生成一组 Eval 看板初始对照实验数据
docker compose exec app uv run python -m app.cli run-eval --kb-id 1 --strategy dense_only
docker compose exec app uv run python -m app.cli run-eval --kb-id 1 --strategy hybrid_rerank
```

## 5. 上线冒烟验收

```bash
# 1. 健康检查（确认 mode 为 prod）
curl -sS http://rag.thejobpolicy.dev/health
# 预期输出: {"status":"ok","mode":"prod"}

# 2. 核查知识库列表与文档状态
curl -sS http://rag.thejobpolicy.dev/api/kbs

# 3. 核查 SSE 流式响应头（确认 X-Accel-Buffering: no 且逐片即时吐出）
curl -i -N -X POST http://rag.thejobpolicy.dev/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"kb_id":1,"message":"儿童含氟牙膏总氟量标准范围是多少？"}'

# 4. 查看 Worker 与应用日志
docker compose logs -n 50 worker
docker compose logs -n 50 app
```

在浏览器中打开：
- 问答与文档摄入工作台：`http://rag.thejobpolicy.dev/`
- Eval 自动化评测与 A/B 看板：`http://rag.thejobpolicy.dev/eval`

## 6. HTTPS 建议（可选）

- **方案 A（推荐，零运维）**：使用 Cloudflare DNS Proxy（Flexible/Full Strict）或宿主机 Caddy 自动签发 Let's Encrypt 证书反代至 `127.0.0.1:80`；若外层仍有反向代理，务必同样关闭 `/api/chat/stream` 的响应缓冲。
- **方案 B（Certbot）**：在宿主机安装 Certbot 签发 `rag.thejobpolicy.dev` 证书后，将证书目录只读挂载到 `nginx` 容器并启用 `listen 443 ssl`。

## 7. 日常滚动升级

```bash
git pull origin main
cd deploy
docker compose up -d --build
docker compose exec app uv run alembic upgrade head
```
