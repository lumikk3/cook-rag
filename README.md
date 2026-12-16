# 尝尝咸淡 · RAG 智能问答系统

> 👉 不熟悉技术？先看 [小白使用说明](使用说明.md)，照抄命令 5 分钟跑起来。

基于 [Anduin2017/HowToCook](https://github.com/Anduin2017/HowToCook)（Unlicense）菜谱语料的检索增强问答系统：用检索保证事实来自菜谱原文，用 Agent 编排处理多约束的复杂需求。

> 这是一份按工程规格书（v2.0）落地的施工图实现。规则、骨架、契约见规格书第 1、4、5 章；执行顺序见第 18 章任务卡。规格书正文已随仓库保存于 `docs/spec_clean.txt`。

## 三分钟跑起来

```bash
# 1. 安装依赖
pip install -e ".[dev]"
cp .env.example .env

# 2. 起本地依赖（Milvus / ES / Neo4j / Redis / Postgres），等到全部 healthy
docker compose up -d --wait

# 3. 拉取语料并建索引
python scripts/fetch_corpus.py
python scripts/build_index.py

# 4. 起服务
python -m uvicorn cookrag.main:app --reload --port 8000

# 5. 验证
curl -s localhost:8000/readyz | python -m json.tool
```

> Windows 提示：PowerShell 5 不支持 `&&`，命令请逐条执行；`make` 未安装时直接运行 Makefile 中等号右侧的命令。
> Docker Hub 在部分网络下不可达，可配置 daemon 镜像源（如 `https://docker.m.daocloud.io`）后再 `docker compose up`。

## 语料来源

- 本地优先：设置 `.env` 的 `CORPUS_LOCAL_PATH` 指向 HowToCook 克隆目录（含 `dishes/` 与 `tips/`）。
- 未设置时 `fetch_corpus.py` 从 GitHub 稀疏检出 `dishes/` 与 `tips/`。
- `data/raw/` 与 `data/processed/` 已 git 忽略，可随时删除重跑。

## 联网兜底（可选）

本地菜谱库被判为「不充分」时会自动联网补一次，结果全程标注「来自网络、未核实」；真查不到就直说查不到，不编。

- 配置：`.env` 填 `WEB_SEARCH_PROVIDER=tavily` + `WEB_SEARCH_API_KEY=tvly-...`（也支持 `bocha` / `serper` / `duckduckgo`）。
- 不配置即关闭：判不足时直接用本地弱相关结果作答，或坦白查不到。
- 一轮对话最多联网 1 次；同一 query 24 小时缓存；每日上限 `WEB_SEARCH_DAILY_QUOTA`（默认 200，0 = 不限）。
- 出网前脱敏：手机号/邮箱/身份证替换占位符，含隐私或忌口表述的整句剔除；`web_search` span 里可查 `redacted` / `query_filtered`。
- 链路：`critic_retrieval` 不足 → expand/rewrite 重试 → `web_search` → 有结果归纳作答（`citation.source=web` 带外链）；无结果 / 超时 / 配额满 → 固定「查不到」话术。

## GraphRAG（图检索）

除了向量 + 关键词，第三条通道是 Neo4j 图：菜 —用到→ 食材、—需要→ 工具、—属于→ 品类、—用到→ 技法、—口味→ 风味、—可替代→ 某物，共 5001 条边 / 374 道菜 / 989 个食材点（食材名先归一，「生抽=酱油」「带皮五花=五花肉」合并成同一节点，合并日志在 `data/processed/merges.jsonl`）。

- 三种查法：**局部**（给食材 + 约束找菜，1–2 跳，同时满足含 A 含 B 不含 C）、**全局**（在 22 份社区摘要里找最贴的几段再展开到菜，适合「有哪些汤」）、**替换**（只走 `SUBSTITUTE_OF` 边，有证据才答）。
- 路由按意图自动判 `graph_mode`（`off / local / global / hybrid`），判不了就走 hybrid 再 RRF；图候选有保底位（`pinned_min=2`），证据按 `evidence_token_budget=1200` 截断。
- 用量数字**只从菜谱原文取**，图里不存克数，避免编造。
- 建库：`python scripts/build_graph.py --rebuild`；只重写图：`--only graph`；校验：`python -m cookrag.graph.verify --graph`。抽取是规则版（零 LLM 成本），社区摘要 L1/L2 走 fast 模型、L0 走模板，结果有缓存。
- 细节见 [使用说明 11.1–11.3](使用说明.md)。

## 多模态（拍照找菜）

`POST /v1/vision/search`（multipart，SSE）→ Chinese-CLIP ViT-B/16 在图库（`rag_dish_images_v1`，346 张 / 覆盖 174 道菜）里按图搜图 → 分数三档决策（≥0.92 直接认、0.84–0.92 给候选、更低就说看不出）→ 需要时把图交给多模态大模型看一眼 → 结果转成意图后走同一条 AgenticRAG 链路。

- 建索引：`python scripts/build_vision_index.py --scan --index`；可选的 VLM 图描述 `--captions`（花钱，默认不跑）。
- 阈值按图-图分布实测定标（0.92/0.84/0.05），换模型或换图库必须重新校准。
- 现状（2026-12-15 重测，已修正评估自身的两个 bug）：纯 CLIP top1 0.41 / top3 0.53；端到端（生产路径）top1 0.50 / top3 0.60，高置信档覆盖 20%、精度 0.75。策略仍是「CLIP 粗筛 + 高分直接定论，中低档请 VLM 复核」——实际跑下来大部分图 CLIP 就定了，VLM 是兜底而不是主力。
- 细节见 [使用说明 11.4](使用说明.md)。

## 知识库目录页

前端左下角「菜谱库 393 道」下面有一条「打开目录 · 看知识库原文 →」入口（也可直接开 `#/library`）：左侧按荤菜/素菜/主食/水产/汤羹/早餐/饮品/甜点/调料/半成品/厨房技巧分类，右侧卡片网格，点任意一条弹出**知识库原始 Markdown**（不是模型复述），可继续搜索、按原文里的链接跳转其他菜谱、或点「问这道菜」直接提问。

- `GET /v1/library`：全量索引（分类计数组装，卡片简介去掉 Markdown 图片/链接语法）。
- `GET /v1/library/doc/{dish_id}`：单条原文 + 出处路径 + 元信息，`dish_id` 含斜杠需分段编码；带目录穿越防护（拒绝绝对路径、`..`，并校验 resolve 后的父目录）。
- 深链：`#/library/<encodeURIComponent(dish_id)>` 刷新后仍直接打开那一条。

## 命令契约（Makefile）

| 命令 | 行为 |
| --- | --- |
| `make up` / `make down` | 起停 docker-compose，up 等到全部 healthy |
| `make fetch` | 拉取语料并生成 manifest |
| `make index` | 全量解析、切块、写三库，幂等 |
| `make fixtures` | 从语料生成测试夹具 |
| `make dev` | 起开发服务，热重载 |
| `make test` | 跑单测（不含 integration） |
| `make test-int` | 跑集成测试（依赖已起） |
| `make eval-fast` / `make eval-full` | 120 条快集 / 500 条全量 |
| `make bench` | Locust 压测，报告输出到 reports/ |
| `make lint` | ruff + mypy |

## 目录

见规格书 4.1。核心：`src/cookrag/` 源码，`scripts/` 数据管道，`data/` 语料与产物，`tests/` 测试，`config/` YAML 配置。
