# 部署到一台公网服务器（demo / 面试演示）

目标：用一台 2C4G 以上的 Linux 机器跑起完整链路（Milvus / ES / Neo4j / Redis / Postgres + 应用），
前面用 Caddy 做 TLS 和反向代理。**不要**把存储端口直接暴露到公网。

## 0. 机器与前提

- Ubuntu 22.04+ / Debian 12+，2C4G 起步；模型加载后常驻内存约 3–4GB，建议 4C8G。
- 已安装 Docker 24+ 与 Docker Compose v2。
- 一个域名（例如 `cook.example.com`）解析到服务器公网 IP。
- 磁盘 ≥ 20GB（模型权重约 8GB + 镜像 + 索引）。

## 1. 拉代码与配置

```bash
git clone https://github.com/lumikk3/cook-rag.git
cd cook-rag
cp .env.example .env
```

`.env` 至少改这几项：

```dotenv
COOKRAG_ENV=prod
JWT_SECRET=<用 `openssl rand -hex 32` 生成，禁止 change-me>
LLM_MAIN_API_BASE=...
LLM_MAIN_API_KEY=...
LLM_MODEL_MAIN=...
LLM_FAST_API_BASE=...
LLM_FAST_API_KEY=...
LLM_MODEL_FAST=...
AGENT_TOOL_LOOP=1          # 开启模型驱动工具循环
WEB_SEARCH_PROVIDER=tavily # 或 none
WEB_SEARCH_API_KEY=tvly-...
RATE_LIMIT_RPM=10          # 公开 demo 建议收紧
TENANT_MODE=on             # 如果要演示登录/多租户
```

## 2. 准备模型与索引

模型权重不打进镜像（约 8GB），首次部署在宿主机下载：

```bash
python -m pip install "huggingface-hub>=0.24,<1"
python scripts/download_models.py
python scripts/fetch_corpus.py
python scripts/build_index.py
python scripts/build_graph.py --rebuild
python scripts/build_vision_index.py --scan --index
```

如果已经有 `models/` 和 `data/`，直接 rsync 上来即可；应用容器会把
`./models` 只读挂载、`./data` 读写挂载。

## 3. 启动

```bash
# 只绑回环，公网访问统一走 Caddy
APP_BIND=127.0.0.1 docker compose --profile app up -d --build --wait

curl -fsS http://127.0.0.1:8000/readyz | python -m json.tool
```

6 个服务都 healthy、`/readyz` 全绿后再接流量。

## 4. Caddy（TLS + 反代）

```bash
sudo cp deploy/Caddyfile /etc/caddy/Caddyfile
sudo sed -i 's/cook.example.com/你的域名/' /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

Caddy 会自动申请证书。确认：

```bash
curl -I https://你的域名/
curl -N https://你的域名/v1/chat -H 'Content-Type: application/json' \
  -d '{"message":"红烧肉怎么做"}'
```

## 5. 安全清单（上线前逐项确认）

- [ ] `COOKRAG_ENV=prod`，`JWT_SECRET` 不是默认值（服务会拒绝启动，这是保护）。
- [ ] `docker compose` 里 Milvus/ES/Neo4j/Redis/Postgres 的 `ports` 仍然只绑 `127.0.0.1`。
- [ ] Neo4j/Postgres/MinIO 默认口令已改；本项目的 compose 默认值只适合本地。
- [ ] `RATE_LIMIT_RPM` 收紧；公开 demo 建议 6–10。
- [ ] `WEB_SEARCH_DAILY_QUOTA` 设上限，避免被刷爆 API 额度。
- [ ] 只读 demo 可关闭 `WRITE_MEMORY` / 登录注册入口，或给 demo 账号限权。
- [ ] 日志里不打印 key；`structlog` 已默认脱敏，但部署后抽查一次。
- [ ] 备份 `data/tenants/` 与 Postgres 卷；重建索引不需要备份 `data/index/`。

## 6. 成本与延迟预期

- 冷启动第一次检索会加载 bge-m3 + reranker（约 50–60s），之后常驻；
  应用启动时会做一次预热（见 `main.py` 的 warmup），首问不必等模型加载。
- 真实上游 LLM 的单词延迟约 8–15s，端到端 p50 受模型供应商限制；
  报告里要区分「服务端可优化」和「上游模型底噪」。
- 想压低延迟：把简单 `recipe_detail` 路由到 fast 模型、开启工具循环时限制
  `AGENT_MAX_STEPS=4`、`AGENT_MAX_TOOL_CALLS=5`。

## 7. 回滚

```bash
docker compose --profile app down
# 代码回滚到上一个 tag/commit，再 up；数据卷不受影响
```