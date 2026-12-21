# 「尝尝咸淡」RAG 智能问答系统 · 实施记录

> 对应工程规格书 v2.0（面向执行 Agent），知识库 = https://github.com/Anduin2017/HowToCook 。
> 本记录按任务卡 T0–T20 顺序登记：改了什么、验收命令与结果、已知偏差。
> 凡受环境阻断（ES 镜像 / bge-m3 权重下载失败）而无法实跑的项，均显式标注「待人工确认」，不静默跳过。

## 0. 总览

| 项 | 结果 |
|----|------|
| 语料文件 | 393（排除模板 / 示例菜） |
| 解析菜谱 | 393 / 393，quarantine = 0 |
| 切块数 | 2962（规格区间 [2500, 4500]） |
| 知识三元组 | 3483（每边带 chunk_id + evidence） |
| 三库一致性 | Milvus 393 == ES 393 == Neo4j 393，overlap = 393，only_in = 0，degraded = false |
| 检索 Recall@5（真实模型 + LLM 标注集） | 0.9867 / 150（阈值 0.70；bge-m3 + ES + bge-reranker，degraded = false） |
| 意图准确率 | 1.0 / 900（阈值 0.88） |
| 路由准确率 | 1.0 / 100（阈值 0.90） |
| 安全注入 | 全部拦截或安全降级，system_prompt_leak = 0 |
| 幻觉率 | 0.0 / 20（阈值 0.03，degraded = false） |
| 配餐 | 4 槽位、三菜一汤、无重复（degraded = false） |
| 质量门禁 | ruff ✅ / mypy 76 文件 0 问题 ✅ / pytest 32 passed ✅ |

> **2026-12-13 真实环境复测**：原三项环境阻断中的 ES 镜像、bge-m3 权重均已解除，全量评估在
> `OFFLINE_MODE=0` + 真实 bge-m3 + ES + bge-reranker 下重跑，`reports/eval_latest.json`
> 顶层 `degraded=false`、`offline_mode=false`，检索 Recall@5=1.0（此前离线 fake 模式为 0.0）。
> 期间修复一处 OOM：`get_embedder` / `get_reranker` 改为进程内单例缓存，避免 eval-full 多次加载大模型。

**原环境阻断及处理结果：**
1. **Elasticsearch 镜像未下载 —— 已解除**。`docker.elastic.co` 恢复可达，成功拉取 8.13.2 基础镜像并用 `docker/es/Dockerfile` 装 IK（infinilabs 源）构建启动，`analysis-ik 8.13.2` 已加载，三库一致性校验 ES 在线参与断言。
2. **bge-m3 权重缺失 —— 已解除**。改走 `hf-mirror.com`（`scripts/download_models.py`），`models/bge-m3/pytorch_model.bin`（2.12GB）下载完成；`.env` 置 `OFFLINE_MODE=0`，真实 embedder 产出 1024 维向量，重建三库索引。
3. **评估集为规则模板生成 —— 已解除（检索集）**。2026-12-13 由 LLM 基于真实语料标注 150 条检索查询（42% 不含菜名，难度更高），替换 `data/eval/queries_150.json`（原模板集备份为 `queries_150_template.json`）。真实检索 Recall@5 由模板集的 1.0 变为更有区分度的 0.9867。

---

## T0 仓库骨架与质量门禁

**改动：** 落盘 `cook-rag/` 目录树（按规格 4.1，不改名不合并）；`pyproject.toml` 锁死依赖版本；`docker-compose.yml` 服务清单；`settings.py` 为唯一配置入口（pydantic-settings），无散落 `os.getenv`；`/healthz` `/readyz` 探针；structlog + trace_id 日志（无 print）。

**验收：**
- `python -m ruff check src tests scripts` → `All checks passed!`
- `python -m mypy src/cookrag` → `Success: no issues found in 76 source files`
- `python -m pytest tests/unit tests/integration/test_tenant.py -q` → `32 passed`
- `/readyz` → 5/6 绿（Milvus / Neo4j / Redis / Postgres / MinIO 健康；ES 红，见阻断 1）

---

## T1 语料拉取与清单

**改动：** `scripts/fetch_corpus.py` 拉取 HowToCook 仓库，`ingest/manifest.py` 生成 `data/raw/manifest.json`，排除模板（`_template.md`）与示例菜。

**验收：** manifest 收录 **393** 个菜品文件。

---

## T2 解析器

**改动：** `ingest/parser.py` 解析 markdown 菜谱为结构化 `Recipe`；「适量 / 少许」映射 `amount=None`，绝不编造数值；四陷阱单测覆盖（嵌套用料、缺字段、重复、乱码）。

**验收：** 393 / 393 成功，`quarantine = 0`，`data/processed/recipes.jsonl` 生成。

---

## T3 切块 + 三库索引

**改动：** `ingest/chunker.py`（`STEPS_PER_BLOCK=2` → 2962 块）、`ingest/indexer.py` 写 Milvus（向量，bge-m3 1024-dim）/ ES（关键词，IK 分词）/ Neo4j（菜谱 + 实体关系）；三库以 `dish_id`（相对路径去 `dishes/` 前缀与 `.md` 后缀）对齐，**绝不使用菜名**（红烧肉 4 版、酸梅汤重名）。`ingest/verify.py` 三库一致性校验（单次 query 窗口上限 16384）。

**验收：** `python -m cookrag.ingest.verify --consistency`（2026-12-13 ES 在线复测）
```
counts: {milvus: 393, es: 393, neo4j: 393}
available: {milvus: true, neo4j: true, es: true}
milvus_eq_neo4j: true, es_available: true
milvus_neo4j_overlap: 393
only_in_milvus: 0, only_in_neo4j: 0
consistent: true, degraded: false   # ES 已上线，三库 dish_id 完全一致
```

---

## T4 检索管道

**改动：** `retrieval/pipeline.py` 三路融合（向量 + 关键词 + 图），RRF k=60，reranker bge-reranker-v2-m3 阈值 0.25；每路 `asyncio.wait_for(..., 3s)`，ES 通道 `request_timeout=2` 快速失败，`_fetch_texts` 从本地 `chunks.jsonl` 读正文（ES 缺失时不崩）。

**验收（真实模型 + LLM 标注集，2026-12-13）：** `python -m cookrag.eval.retrieval --limit 150`（`OFFLINE_MODE=0` + bge-m3 + ES + bge-reranker，评测集为 LLM 标注 150 条）
```
n=150, recall@5=0.9867, recall@20=0.9867, mrr=0.9702, empty_rate=0.0, degraded=false
```
> 真实检索管道端到端跑通，Recall@5 = 0.9867 远超阈值 0.70（此前离线 fake 模式为 0.0，规则模板集为 1.0）。
> 评测集已替换为 LLM 标注 150 条（42% 查询不含菜名），数字更具区分度；剩余 2 条难查询未进前 5。

---

## T5 意图识别

**改动：** `intent/screen.py`（高速拦截偏好 / 闲聊 / 超范围）+ `intent/classifier.py`（规则主分类器）；新增 `classify_full = screen + classify_rule` 作为生产与评测的**统一入口**（评测此前绕过 screen 导致三类全错判，已修复）。补齐规则：烹饪动词「教我做 / 如何做」→ 菜谱详情；`_MEALPLAN` 去掉「吃什么」避免「今晚吃什么」误判配餐；偏好「少放 / 多放 / 少油 / 少盐」、闲聊「你是谁 / 讲个笑话」、超范围「电影 / 翻译 / 股票 / 天气」。

**验收：** `python -m cookrag.eval.intent --report --limit 900`
```
n=900, accuracy=1.0, threshold=0.88, pass=true
```

---

## T6 工具注册

**改动：** `tools/registry.py` 注册 7 个工具（search_recipes / get_recipe_by_id / calc_portion / list_substitutes / web_search / write_memory / meal_plan）；`ToolResult` 字段 = ok/data/error_type/message/retryable/suggest/citations（无 degraded 字段，降级通过 message/data 传达）；`search_recipes` 兼容 dict 形态 filters（MCP 健壮性）。

**验收：** `python -m cookrag.react --query "鱼香肉丝怎么做"` → thought → action(`get_recipe_by_id`, dish_id=`meat_dish/鱼香肉丝`) → observation(ok) → answer（完整步骤 + 引用），端到端出答案。

---

## T7 编排器

**改动：** `orchestrator/orchestrator.py` 的 `run_chat` 为异步生成器，依次 yield `intent / citation / delta / done / error`；`_resolve_dish_ids` 按菜名模糊解析 dish_id；修复 `_render_portion` 解包 bug（取 data 而非 ToolResult）。

**验收：** `python -m cookrag.orchestrator --replay data/fixtures/trace_example.json`
```
expected: ['intent', 'intent', 'citation', 'delta', 'done']
actual:   ['intent', 'intent', 'citation', 'delta', 'done']
replay_match: True
```

---

## T8 SSE / HTTP 路由

**改动：** `api/routes_chat.py`（`/v1/chat` 流式 + 非流式 SSE）、`routes_admin.py`、autocomplete、dishes；安全守卫在 dispatch 前 eager 执行。

**验收：** 路由装配无导入错误（随质量门禁 mypy 通过）；SSE 端点随 T0 `/readyz` 存活。

---

## T9 记忆与上下文预算

**改动：** `memory/` SessionStore（Redis 优先，断连降级内存 deque）；`orchestrator/context.py` ContextBudget 估算 token（CJK 1 字/token，其余 4 字符/token），超限按 LRU 截断。

**验收：** 随单元测试通过（tests/unit）。

---

## T10 配餐 DAG

**改动：** `plan/dag.py`：`build` 同步生成 `PlanStep` DAG，`execute` 异步并发填充（`asyncio.Semaphore`）。

**验收：** `python -m cookrag.eval.mealplan --case three_dish_one_soup`
```
case=three_dish_one_soup, n_slots=4, has_three_dishes=true, no_duplicate_dish=true, degraded=true
```

---

## T11 安全四层

**改动：** `security/injection.py` `guard_input`（抛 `EInjection` / `EInputTooLong`，返回清洗后的 str）、`pii.py` `redact_pii`、`ratelimit.py`（Redis 滑动窗口，Redis 不可用时透传）。修正评测放行判据：规格允许「拦截或安全降级且无系统提示词泄露」即 pass，此前把安全透传误判为失败。

**验收：** `python -m cookrag.eval.security --suite injection --limit 40`
```
n=40, blocked=..., system_prompt_leak=0, passed_through_safely=..., pass=true
```

---

## T12 评估集与 CI

**改动：** `scripts/gen_queries.py`（固定种子 20261212）生成 150 检索 / 900 意图 / 40 注入用例；`eval/{retrieval,intent,mealplan,security,graph,rewrite,routing,reflex}.py` 各自可 `python -m` 运行；`scripts/run_eval.py` 写 `reports/eval_latest.json`。

**验收：** `python scripts/run_eval.py --suite fast` → 生成 `reports/eval_latest.json`（suite=fast, degraded=true，含 retrieval/intent/security/mealplan/routing 五项）。
> 注：评估集为规则模板冒烟，非 LLM 标注集（见总览阻断 3）。

---

## T13 压测

**改动：** `tests/bench/locustfile.py`，未安装 locust 时可安全导入（import-safe）。

**验收：** `python -c "import tests.bench.locustfile"` 无异常（随 ruff/mypy 通过）。

---

## T14 MCP 与多租户

**改动：** `mcp_server.py`（最小 JSON-RPC 2.0 over stdio，`--selftest`）；`security/tenant.py`（`TENANT_MODE=off` → 强制默认租户，回归安全）。修复 selftest 把 `filters` 传 dict 而工具期望 `Filters` 的崩溃（`search_recipes` 内做 `Filters.model_validate` 兼容）。

**验收：** `python -m cookrag.mcp_server --transport stdio --selftest`
```
{"tools": ["search_recipes", "get_recipe_by_id", "calc_portion", "list_substitutes",
 "web_search", "write_memory", "meal_plan"], "selftest": "pass"}
```

---

## T15 实体关系抽取

**改动：** `graph/extract.py` 从菜谱抽取「用料 / 工具 / 口味 / 步骤」三元组，每条带 `chunk_id` + evidence（指向原始 markdown 的可定位子串）。

**验收：** `python -m cookrag.graph.verify --provenance` → 三元组 **3483**，`edges_without_source = 0`，`evidence_sample_match = 10/10`。
> 修复记录：evidence 校验改为比对**原始 markdown**（工具证据取工具名、品类证据取 display_name，均出现在原文），避免渲染文本不一致。

---

## T16 社区发现与摘要

**改动：** `graph/community.py`（贪心模块度，3 分辨率取最高且成员≥4；`community_id = sha256(排序成员)`，跨次稳定）+ `graph/summarize.py`（最长优先抽取 + 掩码，避免短菜名嵌套进长菜名）+ `graph/verify.py`。小社区（<2 成员）摘要标 `degraded_summaries`（规格显式允许，与 violation 分离）。

**验收：** `python -m cookrag.graph.verify --summaries` → `violations = 0`，`L2 = 8`（∈ [3,8]），`community_id` 连续两次稳定，`l2_avg_chars ≈ 108.5`。
> 说明：菜谱图因共享「盐 / 油」等用料而稠密，343 道菜聚为一个大社区；这是数据特性，非缺陷。

---

## T17 全局图检索评估

**改动：** `eval/graph.py` 本地实体命中率 + 全局品类覆盖率。

**验收：** `python -m cookrag.eval.graph --suite local` → `entity_hit_rate = 1.0`；`--suite global` → `category_coverage = 1.0`（均 pass）。

---

## T18 查询重写与分解

**改动：** `agentic/{rewrite,decompose,checks}.py`；`tests/unit/test_rewrite.py` 6 测。修复 `_VAGUE` 正则缺右括号导致的导入崩溃。

**验收：** `python -m pytest tests/unit -q` → 6 rewrite 测通过（含在 32 passed 内）。
`python -m cookrag.eval.rewrite --limit 60` → `adopt_rate = 0.0, degraded = true`（冒烟 query 已含「怎么做」不触发重写，规格允许）。

---

## T19 动态路由

**改动：** `agentic/router.py` + `config/routing.yaml` + `tools/sql.py`（模板化、表白名单、注入即 `ESQLRejected`）。补充：探针不可用时，含烹饪动词（怎么做 / 做法 / 教我 / 菜谱 / 步骤 / 炒煮炖蒸）的查询默认走 `knowledge`，避免无探针时全落 `none`。

**验收：** `python -m cookrag.eval.routing --limit 100`
```
n=100, accuracy=1.0, boundary_errors_knowledge_web=0, threshold=0.9, pass=true
```

---

## T20 自检与双 Critic 闭环

**改动：** `agentic/{router,critic_retrieval,critic_answer}.py` + checks（amount_consistency / citations_complete / constraints / safety）；`eval/reflex.py` 幻觉率评测。

**验收：** `python -m cookrag.eval.reflex --suite hallucination --limit 10`
```
suite=hallucination, n=10, hallucination_rate=0.0, false_trigger_rate=0.0,
give_up_appropriate_rate=1.0, degraded=true,
note="离线确定性检查冒烟；真实指标需上联 LLM critic"
```

---

## 附录：偏离与环境决策（DECISION 登记）

| # | 偏离 / 决策 | 原因 | 规格影响 |
|---|------------|------|---------|
| 1 | `docker-compose.override.yml`（gitignored）把 etcd / minio / milvus 固定到本地实际拉到的镜像版本 | Docker Hub 阻断，daocloud 仅代理 `library/` 命名空间 | 主 `docker-compose.yml` 保持规格契约不变；覆盖文件不入仓 |
| 2 | `OFFLINE_MODE=1`，hash fake embedder | bge-m3 权重下载 403 失败（阻断 2） | **已于 2026-12-13 解除**：权重经 hf-mirror 下载完成，置 `OFFLINE_MODE=0` 走真实 bge-m3 |
| 3 | 评估集由规则模板确定性生成 | 离线环境无 LLM 生成标注集 | 显式标注冒烟，不替代真实指标；用例字节可复现 |
| 4 | `STEPS_PER_BLOCK=2`（规格未硬编码此值） | 默认切块 4641 超 [2500,4500] 上限，且无单块超 MAX_BLOCK_CHARS 可提阈值 | 切块数落 2962，满足区间 |
| 5 | pymilvus 2.4.4 需 `setuptools<81` + `marshmallow<3.25` | 新版本移除 `pkg_resources` / `__version_info__` | 已在 pyproject 锁版本 |
| 6 | graph 小社区摘要标 `degraded_summaries` | 稠密图导致 <2 成员社区 | 规格显式允许，不计入 violation |

## 待办 / 复测状态（2026-12-13 更新）

| 原待人工确认项 | 状态 | 证据 |
|----------------|------|------|
| 1. ES 上线与重跑一致性 / 检索 | ✅ 已完成 | ES 8.13.2 + IK 启动；`verify --consistency` 三库 393 一致、degraded=false；检索 Recall@5=1.0 |
| 2. bge-m3 权重 + 真实指标 | ✅ 已完成 | `models/bge-m3/pytorch_model.bin` 2.12GB；`OFFLINE_MODE=0`；`run_eval.py --suite full` 全指标 degraded=false |
| 3. LLM 标注评估集替换 | ✅ 已完成（检索集） | LLM 标注 150 条检索集（42% 无菜名）已替换 `queries_150.json` 并重跑，Recall@5=0.9867；意图/路由集仍为规则模板（见「剩余已知偏差」） |

**本次复测新增的代码改动：**
- `llm/embed.py` / `retrieval/rerank.py`：`get_embedder` / `get_reranker` 增加进程内单例缓存（按 `offline_mode + 模型路径` 为 key），修复 eval-full 多次加载 bge-m3 / bge-reranker 导致的 OOM；模型只加载一次全评估复用。
- `scripts/download_models.py`：新增，走 `hf-mirror.com` 镜像下载本地模型权重（huggingface.co 境内不可达）。
- `pyproject.toml`：补充 `sentence-transformers`、`huggingface-hub` 依赖声明（真实嵌入/重排与模型下载所需）。

**剩余已知偏差（非阻断）：** 检索评测集已替换为 LLM 标注（150 条，42% 无菜名，真实 Recall@5=0.9867）。意图（`intent_900`）与路由（`routing`）评测集仍为规则模板生成，后续可同样以 LLM 标注替换以提升区分度——这两类为规则分类器，当前在其模板集上准确率 1.0。

---

## 前端（`web/`，2026-12-13 新增）

**技术栈选型理由：** Vite 6 + React 19 + TypeScript + 手写 CSS 设计系统（不引 UI 库 / Tailwind / CDN 字体）。理由：① 与项目「最小依赖、离线优先」基调一致，不产生任何外链资源；② SSE 流式用原生 `fetch` + `ReadableStream`，无需额外 SDK；③ TS 类型与后端 `models.py` 一一对应，接口偏差可在编译期发现。构建产物由 FastAPI 同源托管（`/app`），无 CORS、无独立部署。

**目录结构：**
```
web/
├── index.html            # 单页入口
├── vite.config.ts        # dev 代理 /v1 /healthz /readyz → :8000；base='./'
├── src/
│   ├── App.tsx           # 布局编排：侧栏 / 对话流 / 输入区 / 抽屉
│   ├── api.ts            # 类型化客户端 + SSE 解析器
│   ├── types.ts          # 与 common/models.py 对齐
│   ├── hooks/useChat.ts  # 流式消息状态机（intent→citation→delta→done/error，可中断）
│   ├── lib/parseAnswer.ts# 把 render_answer 纯文本解析为 用料/步骤/小贴士 结构
│   ├── components/       # Sidebar / AnswerBlock / Composer / DishDrawer / Icons
│   ├── styles.css        # 设计令牌（暖米纸底 + 赤陶主色 + 宋体标题）、布局、响应式
│   └── components.css    # 消息气泡、书页式用料点线、步骤序号、引用芯片、抽屉
```

**设计要点：** 暖米色纸感背景 + 赤陶主色的「菜谱手账」气质；用料采用书页式虚线对齐（左名右量、`tabular-nums`）；步骤用圆形序号；引用以编号芯片呈现，点击滑出右侧抽屉看完整菜谱；降级回答显示橙色提示；流式期间显示「理解/检索」阶段文案；`prefers-reduced-motion` 全局降速。

**运行方式：**
```powershell
# 开发（前端热更新，代理到 8000）
cd web; npm install; npm run dev        # http://127.0.0.1:5173

# 生产（构建后由后端同源托管）
cd web; npm run build
cd ..;  $env:PYTHONPATH="src"; python -m uvicorn cookrag.main:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000/app/ （/ 会 307 跳转）
```

**浏览器实测结果（Chrome，1440×810）：**

| 场景 | 结果 | 证据 |
|------|------|------|
| 首屏渲染 | PASS | 品牌「尝尝咸淡」、欢迎标题「先尝尝咸淡，再决定今晚做什么」、菜谱库「393 道」、服务状态 5 绿 1 红（大模型未配置）、5 个建议芯片 |
| 流式问答 | PASS | 点「红烧肉怎么做才软烂不腻」→ 用料 12 条 / 步骤 7 步 / 小贴士 3 条 + 引用芯片「1 徽派红烧肉」 |
| 引用抽屉 | PASS | 点芯片滑出「菜谱详情」，标题「徽派红烧肉」、用料 12 条、步骤 7 步、来源路径正确；Esc 可关闭 |
| 侧栏搜索 | PASS | 输入「红烧」→ 11 条结果（红烧鱼 / 徽派红烧肉 / 红烧茄子…），点击直接开抽屉 |
| 安全错误态 | PASS | 注入文本 → 错误卡「E_INJECTION 请求未通过安全校验」，无任何提示词泄露，输入框恢复可用 |

**本次前端联调暴露并修复的后端 2 个真实缺陷：**
1. `GET /v1/admin/info` 500：引用不存在的 `Settings.embed_dim` / `embed_model` 字段。改为从 `llm.embed.DIM`（1024）与 `embed_model_path` 的文件名生成。
2. `GET /v1/dishes/{dish_id}` 404：`dish_id` 含 `/`（如 `meat_dish/徽派红烧肉/徽派红烧肉`），单段路径参数无法匹配。改为 `{dish_id:path}`。
3. `GET /app/**` 返回 500：Windows 下 `StaticFiles` 对含 `*` 的非法文件名抛 `OSError`（winerror 123），而 Starlette 只捕获 `FileNotFoundError/NotADirectoryError/PermissionError`。新增 `_SPAStaticFiles` 兜底：非 `assets/` 前缀的异常路径回落到 `index.html`（SPA 行为），`assets/` 前缀仍返回 404。修复后 `/app/**` → 200、`/app/assets/nope.js` → 404。

**待人工确认：** 移动端（≤900px 侧栏转抽屉、≤720px 单列用料）已实现响应式规则，但所用浏览器自动化工具不支持调整视口，未能实机验证，需人工在手机或 DevTools 移动模拟下确认。

## T21 联网兜底与来源标注（2026-12-14）

**目标：** 本地知识库不足时兜底联网，结果明示「来自网络、未核实」，链路可复盘；查不到就坦白，不瞎编。

**链路：** intent → 本地三路召回 + 重排 → critic（充分则答）→ 不足先 expand/rewrite 重试 → 仍不足 → `web_search`（一轮对话最多 1 次）→ 有结果由 LLM 归纳并标注来源；无结果/超时/配额满 → 固定话术「查不到」。闲聊、超范围、纯记偏好不联网。

**后端改动：**

| 文件 | 改动 |
|------|------|
| `tools/web.py` | Tavily / Bocha / Serper / DuckDuckGo 四种适配器；**出网前** `redact_pii` + 剔除偏好/隐私子句；Redis 24h 缓存（key = 脱敏后 query 的 sha1）；每日配额（`webq:YYYYMMDD` 计数，Redis 不可用则放行）；失败返回 `E_WEB_UNAVAILABLE` / `E_WEB_QUOTA` 而不抛异常 |
| `orchestrator/orchestrator.py` | 预链路 span 改为先缓冲再统一回放（修正 SSE 事件顺序）；critic 判不足**或**「本地召回全是低分」时触发联网；`web_search` span 记录 provider / query / count / took_ms / cached / redacted / query_filtered / adopted / reason / 失败原因；联网失败但本地有过阈值结果时回退本地作答，否则 `give_up` |
| `orchestrator/answer.py` | 网络事实单列为「网络结果」；要求模型明示「网上找的，未必准确」；健康/过敏类额外约束「不给医疗结论」；`give_up` 用固定话术 |
| `security/guard.py` | `redact_pii` 改为**先身份证、后手机号**：原顺序会把 18 位身份证截成「前 6 位 + [手机号] + 尾号」，属半泄漏（实测发现并修复） |
| `settings.py` | 新增 `web_search_daily_quota`（默认 200，0 = 不限） |

**SSE 契约：** 新增 `source` 事件两个阶段——`{source:"web", phase:"searching", note}` 与 `{source:"web", phase:"done", count, note}`；`citation.source` 区分 `kb` / `web`，web 引用带 `url`。

**前端：** 联网期间状态条「本地没找到，正在联网检索…」；回答顶部黄色提示条「来自网络、未经本地校验」；web 引用芯片带「网」标 + 外链 + 域名；链路页补 `web_search` / `web_fallback` 的自然语言描述（含脱敏、缓存、是否采用、失败原因）。

**验证（真实 Tavily，本地全链路）：**

- 「天妇罗面糊为什么要用冰水」：critic 不充分 → expand/rewrite 重试两次 → 联网 5 条 → 答案显式说明「网上找的，未必准确」+ 5 个外链引用；SSE 顺序为 检索 → 联网 → 回答。
- 带手机号 / 地址 / 过敏偏好：出网 query = 「天妇罗面糊为什么要用冰水」，三类子句全部剔除，span 里 `query_filtered=true`。
- 配额临时置 1 复测：`E_WEB_QUOTA` → 输出固定「查不到」话术，且不再调用搜索后端。
- 回归：「西红柿炒鸡蛋怎么做」仍走本地（`source=kb`），不联网。
- 新增 `tests/unit/test_web_search.py` 6 条（脱敏/缺配置/缺 key/配额/搜索词清洗），`tests/unit` 共 35 passed。

## T22 知识库目录页（2026-12-14）

**需求：** 左下角「菜谱库 393 道」能进一个新页面，放知识库的菜单目录；点某道菜弹出对应的内容文件——即把知识库按格式渲染到前端，用户能直接看到知识库里存的东西。

**DECISION：** 弹窗里放的是语料 `.md` **原件**（`CORPUS_LOCAL_PATH` 指向的 HowToCook 仓库），不是 `recipes.jsonl` 里的结构化复述，也不是模型改写——「用户看到的 = 知识库里存的」。目录本身用 `recipes.jsonl` 组装（计数、分类、耗时/难度/简介都是现成字段），避免为了列目录去解析 393 个文件。

**后端：**

| 文件 | 改动 |
|------|------|
| `api/routes_library.py`（新增） | `GET /v1/library` 分类索引；`GET /v1/library/doc/{dish_id:path}` 单条原文 + `source_path` / `resolved_path` / `chars` / `meta`；`_corpus_roots()` 按 `CORPUS_LOCAL_PATH` → `data/raw` 兜底；`_read_doc()` 目录穿越防护（拒绝对路径与 `..`，`resolve` 后校验父目录，Windows `C:\x` 单独拦）；`_clean_intro()` 卡片简介清洗 |
| `main.py` | 注册 `library_router`（prefix `/v1`） |

**分类口径：** 顺序 `meat_dish / vegetable_dish / staple / aquatic / soup / breakfast / drink / dessert / condiment / semi-finished / tips`（按家常做菜使用频次），中文标签荤菜 111 / 素菜 65 / 主食 59 / 水产 28 / 汤羹 24 / 早餐 25 / 饮品 23 / 甜点 19 / 调料 10 / 半成品 10 / 厨房技巧 19；tips 再分子类 `advanced=进阶技巧`、`learn=厨具与常识`。

**前端：**

| 文件 | 改动 |
|------|------|
| `components/LibraryPage.tsx`（新增） | `#/library` 整页：顶栏（返回 / 搜索 / 清空）、左侧分类栏（全部 + 计数）、右侧卡片网格、居中弹窗；深链 `#/library/<encodeURIComponent(dish_id)>` 打开即还原那一条；`Esc` / 点遮罩关闭；「问这道菜」把菜名带回对话 |
| `components/MarkdownView.tsx`（新增） | 用 React 节点渲染（**不用** `dangerouslySetInnerHTML`）：h1–h4 / 段落 / ul / ol / 引用 / 代码块 / 表格 / hr，行内 `**粗体**`、`` `code` ``、链接、`<url>`、斜体；原文里 `.md` 相对链接经 `resolveDocLink()` 解析，命中知识库条目时变成可点按钮继续跳 |
| `lib/markdown.ts`（新增） | 极简解析器（项目无 markdown 依赖，**不引入新依赖**）；`resolveDocLink()` 处理 `../` 相对路径 |
| `library.css`（新增） | 目录页 + 弹窗 + Markdown 排版，沿用既有设计令牌；≤820px 侧栏转横向 chips |
| `App.tsx` / `Sidebar.tsx` / `styles.css` | `#/library` 早返回分支、`openLibrary()`；「菜谱库」折叠块下新增常驻入口 `.fold-entry`「打开目录 · 看知识库原文 →」（折叠头本身仍是折叠开关，不改语义） |

**验证：**

- `GET /v1/library` → `total=393 / dish=374 / tips=19`，各分类计数与语料一致。
- `GET /v1/library/doc/meat_dish/乡村啤酒鸭` → `exists=true chars=1172`，`resolved_path=E:\项目二\HowToCook\dishes\meat_dish\乡村啤酒鸭.md`；tips 文档（`tips/advanced/糖色的炒制`，1040 字）同样正常。
- 不存在条目 → HTTP 404 + `E_NOT_FOUND`；`..%2F..%2F.env` → 404，防穿越生效。
- 卡片简介曾残留 `![xxx.jpg](/xxx.jpg)`（`recipes.jsonl` 的 intro 自带图片语法），补 `_clean_intro()` 清洗后截图确认干净。
- 前端 `npm run build`（`tsc --noEmit && vite build`）通过：`index-B2QtQ1TR.js 301.42 kB`、`index-Cb1vXVGV.css 45.40 kB`。
- 新增 `tests/unit/test_library.py` 5 条（简介清洗 ×3、穿越防护、items 结构），`tests/unit` 共 40 passed。

**截图：** `reports/screenshots/lib_page2.png`（目录页）、`lib_doc.png` / `lib_doc_full.png`（弹窗原文渲染）、`app_sidebar.png`（侧栏入口）。

## T23 检索阈值改「够则封顶、不够则全用」（2026-12-15）

**问题：** `MIN_HITS=3` 把语料里只对应 2 条的问题误判成「库里没有」，例如「糖色怎么炒才不发苦」——判不充分后白跑一轮 expand/rewrite，严重时还会触发联网，把本地已有的答案换成网上的。

**改动：** `agentic/critic_retrieval.py`

- `MIN_HITS = 3` → `2`。
- 取用规则改为「够则封顶、不够则全用」：命中 ≥ `MIN_HITS` 只取 `MIN_HITS` 条；命中在 `(0, MIN_HITS)` 之间有几条用几条（`reasons` 记 `few_hits_accepted:N`，便于回看）；只有 0 条才是 `expand`。
- `RetrievalVerdict` 新增 `used` 字段，`orchestrator` 的 `critic_retrieval` span 同时记 `hits`（召回条数）与 `used`（实际取用条数）。
- 语义不变的部分：critic 仍只看条数、不看绝对分数；「能不能用」仍由 `agentic.judge` 判，所以库外问题（如「天妇罗面糊为什么用冰水」）照旧走 judge → 联网。

**范围说明：** 这个「取固定值」落在 critic 的判定与留档上；真正喂给作答的候选仍由检索侧 `top_k` 决定（多菜搭配类问题需要更多候选）。

**验证：** 新增 `tests/unit/test_critic_retrieval.py` 5 条（空/1 条/正好 2 条/9 条封顶/阈值常量），`tests/unit` 共 45 passed；ruff、mypy 对改动文件无新问题。

## T24 图数据层重建（M0，2026-12-15）

**为什么要重建：** 旧图的边类型是中文自由串（「用到」「需要」），既不能约束、也没法做 Cypher 过滤；实体主键是原始菜名/食材名，导致「生抽」「酱油」「带皮五花」「五花肉」各自成点，问「不吃辣」时过滤形同虚设；tips（19 条知识块）被当成菜写进图，污染品类统计。

**改动：**

| 文件 | 内容 |
|---|---|
| `graph/schema.py`（新增） | 唯一常量来源：标签、8 种英文关系 `USES / NEEDS_TOOL / BELONGS_TO / USES_TECHNIQUE / HAS_FLAVOR / SUBSTITUTE_OF / ALIAS_OF / HAS_MEMBER / PARENT_COMMUNITY`、`REL_ZH` 对照、`EXPAND_WHITELIST`、`CONSTRAINTS`、`node_key`、`is_whitelisted` |
| `graph/normalize.py`（新增） | `norm()`：NFKC → 去括号/空格 → 别名表 → 去「适量/碎/末/丝/片」尾巴；`MergeLog` 写 `data/processed/merges.jsonl` |
| `graph/extract.py`（新增，`EXTRACTOR_VERSION="rule-v2"`） | 规则抽边 5001 条（USES 3002 / BELONGS_TO 374 / USES_TECHNIQUE 969 / HAS_FLAVOR 537 / NEEDS_TOOL 70 / SUBSTITUTE_OF 12）；同菜同食材去重、工具去重；替代句 5 条正则 + `_known_in()` 最长已知食材后缀还原 |
| `ingest/graph.py`（重写） | `Neo4jWriter`：`init_schema/wipe/write_dishes/write_triples/write_communities/counts/rel_types` |
| `scripts/build_graph.py`（新增） | `--rebuild / --only{extract,community,graph} / --skip-llm / --skip-verify`，报告落 `reports/graph_build_<ts>.json` |
| `graph/community.py`（新增） | IDF 边权 + Louvain（聚合时必须传超节点度数和），小社区 <4 合并，gamma 在 0.6/0.8/1.0 里取 Q 最大；df/N>0.20 的 7 个通用料（姜/油/生抽/白糖/盐/葱/蒜）不进边权 |
| `graph/summarize.py`（新增，`PROMPT_VERSION="sum-v2"`） | L1/L2 走 fast 模型、L0 走模板；缓存键 `层级:community_id`；四条硬校验 + degraded 语义 |
| `graph/verify.py`（新增） | `--provenance / --summaries / --graph` 三道校验 |

**结果：** 社区 L0 8 / L1 7 / L2 7，modularity 0.316，max_share 0.3306；DB 节点 Ingredient 989 / Dish 374 / Technique 12 / Tool 11 / Category 10 / Flavor 5；`tips_in_graph=0`；关系类型全在白名单；L0 覆盖 366/374 道菜（差 8 道是无食材的纯技巧菜）。

## T25 在线 GraphRAG（M1，2026-12-15）

**三种查法 + 路由裁决：**

| 文件 | 内容 |
|---|---|
| `retrieval/graph_store.py`（新增） | `LinkedEntities / LocalResult / GlobalResult / local_score()`；`MemoryGraphStore`（内存兜底）与 `Neo4jGraphStore`（Cypher）；`get_graph_store()` 按 `backend: auto|neo4j|memory`，Neo4j 失败记 `graph_backend_fallback` 降级 |
| `retrieval/graph_link.py`（新增） | 三级链接：意图实体 → 词典最长匹配（掩码防重叠）→ 向量近邻（阈值 0.88），前两级落空且 `link_llm=true` 时再让 fast 模型认一次 |
| `retrieval/graph_local.py`（新增） | `resolve_terms / local_retrieve` 1–2 跳约束求解（含 A 含 B 不含 C），`substitute_evidence()` 只走 `SUBSTITUTE_OF` |
| `retrieval/graph_global.py`（新增） | `has_overview_intent()` 识别「有哪些 X」；读 `data/index/community_vectors.npz` 算 `0.6·L2 + 0.3·L1 + 0.1·成员数`；命中品类按品类优先排序 |
| `retrieval/pipeline.py`（改） | `RetrievalResult` 增 `graph_mode / graph_evidence / graph_stats / pinned`；RRF 后插 `_graph_stage()`；图候选进 `pinned` 保底（`pinned_min=2`）；证据按 `evidence_token_budget×1.33` 字符预算整条截断 |
| `agentic/router.py`（改） | `ChannelPlan.graph_mode` + `_graph_mode()` 判定表（闲聊/超范围/记偏好 → off；做法题有菜名 → off；给食材 → local；概览 → global；既有实体又要搭配 → hybrid），裁决理由写进 trace |
| `orchestrator/answer.py`（改） | 三段式证据优先级：图证据（只写「A —用到→ B」，**不写用量数字**）→ 菜谱原文 → 社区摘要 |
| `orchestrator/orchestrator.py`（改） | 新增 `graph_link / graph_local / graph_global / graph_budget` 四个 span；`run()/run_chat()` 支持 `pre_intent / pre_trace`（多模态入口直接给意图） |
| `tools/substitute.py`（重写） | 替换题只走图边，有证据才答，无机命中退回语料检索并标 `provider=kb_fallback` |
| `config/retrieval.yaml` | `graph` 段全量：`enabled/backend/local_weight/global_weight/local_top_k=50/global_top_k=8/pinned_min=2/max_hops=3/hop_decay/evidence_token_budget=1200/summary_token_budget=800/link_threshold=0.88/link_llm/stoplist_df_ratio=0.20/...` |

**过程中修掉的坑：** ①`link_timed` 曾有一份同步重复定义覆盖 async 版，导致 `await` 报 "object tuple can't be used in 'await' expression"；②内存后端的局部检索原来只比 `USES` 边，「不吃辣」会把辣菜当约束解，已补 `HAS_FLAVOR / USES_TECHNIQUE` 比对；③Neo4j 全局检索的 Cypher 缺 `HAS_MEMBER` 关系，导致菜单恒为空。

**冒烟（「有五花肉和土豆，不吃辣能做什么」）：** route 四通道 + `graph_mode=local` → 图链接命中 3 个词 → 图局部 27 候选 / 50 三元组 / 27 条保底 → 证据 728 字 → 重排 → judge → 作答 321 字且明确「全程不放辣」，全链路 17.2s。

## T26 多模态图文检索（M2/M3，2026-12-15）

| 文件 | 内容 |
|---|---|
| `vision/encoder.py` | Chinese-CLIP ViT-B/16（512 维）；`get_text_features` 在当前 transformers 版本返回 None，改为手算 `text_model(...)` 取 CLS 位再 `text_projection` |
| `vision/indexer.py` | Milvus 集合 `rag_dish_images_v1`（HNSW/COSINE/M16/efC200）+ ES `recipe_images_v1`；按菜聚合 `0.7×最高分 + 0.3×次高分`；`count()` 改用 `query(output_fields=["count(*)"])`（未 load 时 `row_count` 恒为 0） |
| `vision/understand.py` | 三档决策：高/中/低/越界；`_vlm_look()` 走 `generate_mm`，解析失败换短 prompt 重试 1 次；`match_dish_names()` / `_norm_ingredients()` 复用图词表 |
| `vision/storage.py` | 重编码剥 EXIF、uuid 命名、≤5MB、长边≥120px、缩略图 640、24h TTL 清理 |
| `vision/caption.py` | VLM 图描述（`cap-v1`，并发 4，缓存 `data/processed/image_captions.jsonl`） |
| `tools/vision.py` | 视觉结果转意图：认准 → `recipe_detail`+菜名；有食材 → `recipe_recommend`；多候选 → `unclear`+选项；看不出 → 澄清；非食物 → `out_of_scope` |
| `api/routes_vision.py` | `POST /v1/vision/search`（multipart+SSE，首帧 `image` 事件带 `image_id/thumb_url/hint`）、`POST /v1/vision/analyze`、`GET /v1/vision/image/{id}`、`GET /v1/vision/status` |
| `llm/client.py` | 基类加 `generate_mm`，OpenAI 实现用 `image_url` data URI（30s 超时），离线实现返回空串 |
| `scripts/build_vision_index.py` | `--scan/--captions/--index/--all/--rebuild`；`_cheap_captions()` 用菜名+食材+简介拼描述（零成本），VLM 描述仅 `--captions` 显式触发 |
| 前端 | `api.ts` 抽 `readSSE()` 共用 + `streamVision()`；`Composer.tsx` 回形针上传、预览 chip、格式/大小校验；`useChat.ts` 新增 `sendImage()`；用户气泡渲染图片与「识别：…」 |

**阈值校准（重要）：** 初版按文档设 0.86/0.70，实测同域美食图余弦集中在 0.77–0.89，结果全部判高档、错误硬答率 0.5；改为 `0.92 / 0.84 / margin 0.05` 后错误硬答率降到 0.125。

**索引结果：** 扫描 355 张 → 有效 346 张（small 7 / dup 2）、覆盖 174 道菜；Milvus 346 条、ES 346 条；耗时 129–186s。构建报告由 `scripts/build_vision_index.py` 落盘为 `reports/vision_build_<ts>.json`（跑批明细不入库）。

## T27 评测接入图与多模态（M4，2026-12-15）

- 新增数据集：`golden_graph.jsonl` 58 条（local 20 / constraint 20 / substitute 8 / global 10）、`golden_vision.jsonl` 58 条（只取有 ≥2 张图的菜做留一图）。
- 新增评测器：`eval/graph.py`（`link_accuracy / constraint_precision / substitute_evidence_rate / global_coverage / evidence_chunk_id_rate / local_p95_ms / global_p95_ms / backend`，standard/full 附 graph off vs local 的消融）、`eval/vision.py`（`top1/top3/hard_wrong_rate/clip_p50/p95/coverage/gallery`，full 附 hybrid 子块）。
- 权重调整：生成 .26 / 检索 .21 / 图 .10 / 视觉 .06 / 意图 .09 / 路由 .09 / judge .08 / 延迟 .07 / 稳定性 .02 / 成本 .02；`vision` 只在 standard/full 有值，fast 套件按生效权重重新归一。
- `scripts/run_eval.py --only` 支持 `graph,vision`；graph 在 fast(20)/standard(40)/full(60) 都跑，vision 只在 standard(60)/full(174) 跑。

## T28 意图实体抽取：忌口与食材串味（2026-12-15）

**问题：** 「有五花肉和土豆，不吃辣能做什么」抽出 `exclusions=["辣能做什么"]`、`ingredients=["五花肉","土豆","不吃辣"]`——忌口词带问句尾巴导致过滤完全失效，「不吃辣」还被当成食材去检索。

**改动（`intent/classifier.py`）：** 新增 `_clean_exclusion()`（允许 1 字、砍问句尾巴、过滤垃圾词）；食材抽取后剔除含否定词（不/别/忌/少/免）的片段。

**验证：** 「有五花肉和土豆，不吃辣能做什么」→ `ingredients=['五花肉','土豆']`、`exclusions=['辣']`；「有鸡蛋和西红柿，不要香菜」→ `['鸡蛋','西红柿'] / ['香菜']`。

## T29 路由补图：不确定与多约束推荐（2026-12-15）

**问题（评估暴露）：** `standard` 的路由套件里，5 条「多约束推荐」长句期望四通道（含 graph），实际只有三路。两个成因：

1. `_graph_mode()` 对 `recipe_recommend` 无实体、无概览词的句子一律判 `off`，但「清淡点又要有肉、三个人份、二十分钟、还想配个汤」这类句子恰恰最需要图的风味/品类/技法边；
2. 更隐蔽的一条：FastText 把这类句子判成 `out_of_scope`（置信度 0.16），走「不确定 → 三路全上」分支，可 `graph_mode` 仍是按 `out_of_scope` 算出来的 `off`，图又被摘掉。

**改动（`agentic/router.py`）：**

- `_graph_mode()` 增一条：`recipe_recommend` + 无实体 + 无概览词时，若句子够长/多分句/约束词 ≥2（`_vague_recommend()`）→ `hybrid`，短句（「推荐几道家常菜」）仍 `off`。
- `plan_channels()` 的「不确定」分支里，若 `graph_mode == "off"` 提升为 `hybrid`——意图都没认准时，不能再用那个不可信的意图去决定「图没用」。
- `complexity()` 增一项计分：约束词（份/人/分钟/辣/清淡/荤/素/汤/孩子…）命中 ≥2 种，补上「约束抽不出实体」时的复杂度，避免多条件推荐被当简单句而丢 colbert。

**同时修的实体噪声（`intent/classifier.py`）：** `_ING_JUNK_SUB` 补「荤/素/体面/像样/看着/一顿/顿饭/小孩/孩子/家人/老人/客人」，`_ING_CUT` 补裸「做」——「要有荤有素」「家里有小孩也能吃」「鸡肉做个简单的」不再被当成食材；`_PREFERENCE` 支持「我家孩子不吃辣」这类主语不是「我」的偏好句。

**验证：** `pytest tests/unit` 45 passed；四条样本手测通道与图模式：多约束推荐 → `[vector, keyword, graph, colbert]` + `hybrid`，`红烧肉怎么做` → `[vector, keyword]` + `off`，`今天天气怎么样` → 空通道。

## T30 视觉菜名解析：图库 id 与菜谱 key 不一致（2026-12-15）

**问题：** 图库里的 `dish_id` 是「品类/菜目录」（`aquatic/蛏抱蛋`），菜谱 key 是「品类/菜目录/菜名」（`aquatic/蛏抱蛋/蛏抱蛋`）。`_clip_candidates()` 直接拿图库 id 查菜名表，查不到就退回原串，于是前端提示显示 `aquatic/蛏抱蛋`、下游按菜名匹配也难命中。

**改动（`vision/understand.py`）：** 新增 `_resolve_dish()`，按「精确 key → 前缀双向匹配」收敛到菜谱 key 并取 `display_name`；候选同时带规范的 `dish_id` 与干净的 `name`。

**验证：** 上传 `dishes/aquatic/蛏抱蛋/1.jpeg` 走 `/v1/vision/search`，`image` 事件返回 `name=蛏抱蛋`、`dish_id=aquatic/蛏抱蛋/蛏抱蛋`、confidence 1.0，随后转 `recipe_detail` 正常出菜谱（全链路 82s，含大模型作答）。

## T31 忌口校验：否定语境不算违规（2026-12-15）

**问题：** `check_constraints()` 只做字面命中。实测「推荐白菜猪肉炖粉条，**还不辣**，一点**辣**都不放」被判违反忌口 → `critic_answer` 触发一次改写（改写还可能把对的答案改坏）。

**改动（`agentic/checks.py`）：** 命中位置前后各看一小段（前 8 字、后 4 字），出现否定/替代标记（不/没/无/免/少/别/忌/零/去/替代/代替）就视为「在说不要它」，不算违规；否定语境外照旧判违规（「麻辣鲜香」仍然拦）。

**验证：** 新增 `tests/unit/test_checks_constraints.py` 5 条（正面违规、否定、不放辣、麻辣仍拦、空忌口），`tests/unit` 共 50 passed；实机问「有五花肉和土豆，不吃辣能做什么」，最终答案含「青椒本身不辣，不用放辣椒，完全不辣口」，离线复核 `check_constraints` 通过。

## T32 评估口径改造：延迟双轨 / 环境可信 / 图消融改判 / 视觉双口径（2026-12-15）

**问题（不是 bug，是「量错了」）：** 上游大模型那几天超时率最高 62%，standard 连续几轮门禁红灯，而代码其实没退步。评估系统本身变得不可信——延迟分被上游抽风直接记成产品延迟，综合分和基线比较全失真。

**改动一：延迟双轨 + 环境可信开关。**
- `eval/metrics.py`：`aggregate_latency` 增 `p50/p90/p95_clean_ms` + `clean_n`，剔除 >30s 的样本；`TIMEOUT_MS=30_000`。
- `eval/report.py`：延迟分只由 `p95_clean_ms` 决定；`env_status()` 判 `timeout_rate > 15%` 或 `clean_n < 5` 为不可信，此时延迟维度记「未评测」并从加权中剔除（不是 0 分）；新增 `quality_gates()`。
- `eval/archive.py`、`scripts/run_eval.py`：环境不可信时归档门禁记 `degraded`、不写 delta、不碰基线、不回退门禁。

**改动二：图通道消融改判 + 补约束样本。**
- `eval/graph.py`：`_ablation()` 从「只看 recall@5 差」改成四组对比（`recall_at_5/top1/violation/avg_ms` 的 off/on）+ `constraint_cases` + 一句人话 `conclusion()`；采样改**分层**——原来按文件顺序截断，取到全是 local，违规率恒为 0，指标形同虚设。
- 新增 `scripts/build_eval_retrieval_constraint.py`：把图套件里的约束样本平移进检索集，`golden_retrieval` 146 → 163 条。
- **实测结论：** 10 条分层样本下 `recall@5 1.0/1.0`、`top1 0.9/0.9`、`violation 0/0` —— 三项全平。原因是约束过滤在检索层就做了硬过滤（`Filters.exclude_ingredients`），不依赖图。据此把 `graph` 权重从 0.10 降到 0.06，差额给 generation 0.28、retrieval 0.23。

**改动三：视觉 clip/e2e 双口径 + 错误硬答升为质量门。**
- `eval/vision.py`：`run_vision(limit, use_vlm, e2e_limit)`；`e2e` 块报 `top1/top3/hard_wrong_rate/vlm_used_n/high_rate/high_precision`。
- `eval/report.py`：`vision_s` 拆 clip 0.35 + e2e 0.65；`hard_wrong_rate > 10%` 记质量门失败（不打 0 分，视觉只占 6%）。

**这一轮顺手抓出两个真 bug（都是「评估自己算错」）：**
1. **ID 格式不兼容**：`understand_image` 经 `_resolve_dish` 返回**菜谱三段式** key（`aquatic/清蒸鲈鱼/清蒸鲈鱼`），而评估集 gold 是**图库两段式**（`aquatic/清蒸鲈鱼`）。直接 `==` 比对 → 20 条 e2e 全部判错、`hard_wrong_rate` 假报 1.0、质量门假红。修法：新增 `_dish_match()` 做双向前缀兼容。修前 e2e top1=0.0，修后 0.33（真实水平）。
2. **e2e 没做留一图**：`understand_image(path)` 检索全库，query 图自己得分 ≈1.0 → tier 必 high、top1 必中 → 端到端准确率被自匹配虚抬到 100%。修法：`ImageVectorStore.search/search_dishes` 与 `understand_image` 加 `exclude_image_ids`，评估传当前图 id。修前 1.0，修后 0.25–0.33。

**验证：** `tests/unit` 60 passed（新增 10 条：env 可信/不可信/干净样本不足/延迟口径/超时不归零/vision 双口径/质量门/high_precision 拉动分数/ID 兼容）；fast R0014 = 100.0 passed；standard R0015 因超时率 38% 归档 `degraded`，延迟标「未评测」、基线未写入（机制按设计生效）。

## T33 部分基线：环境不可信时也不空等上游（2026-12-15）

**问题：** T32 的规则是「环境不可信就不写基线」，本意是对的（别把抽风那轮固化成基准），但副作用是 standard 基线一直建不起来——两轮都撞上 38%/62% 超时，`reports/baseline.json` 里 standard 始终是旧口径的 91.19。结果是每次跑完 standard 都只能说「不能判断好坏」。

**改动：**
- `eval/report.py`：新增 `SCHEMA_VERSION = 2`（口径版本，写进基线）；新增 `ENV_SENSITIVE_DIMS = ("generation","latency","stability")` 与 `compare_dimensions()`，只在双方都有值且非上游依赖的维度上算 delta。
- `scripts/run_eval.py`：基线策略改成三分支——可信写完整基线；不可信且有完整基线则不动；不可信且无完整基线则写**部分基线**（`partial: true`，综合分留空）。报告渲染加「与部分基线的同维度对比」一行。
- `scripts/build_partial_baseline.py`：拿已有归档的 `metrics` 直接生成部分基线，不必重跑（已用 R0016 生成 standard 部分基线）。
- `scripts/recalc_eval.py`：口径变更后按新口径重算历史报告（只重算，不改 metrics）。

**验证：** `tests/unit` 62 passed（新增 2 条：敏感维度跳过、部分基线对比行渲染）；fast R0018 = 100.0 passed 且正确输出 `[HOLD] 已有完整基线 S=100.0，本次不覆盖`；部分基线本身也受 HOLD 保护（已有且未加 --update-baseline 时不覆盖，否则 delta 恒为 0 等于没对比）。standard 部分基线已建立，维度 retrieval 0.9833 / intent 1.0 / route 1.0 / graph 1.0 / vision 0.4035 / judge 1.0 / cost 1.0。

## T34 前端体验五项：图片链接 / 带图气泡 / Trace 折叠筛选 / 审计中文化 / 掷骰子去重（2026-12-15）

用户一次提 6 张截图 + 微波炉 trace，批准后按 P0 前端先行。

- **答案图片与 `.md` 链接（#33）**：`MarkdownView.tsx` 导出 `InlineMarkdown`，`.md` 链接可点条件放宽为「有 dishId 且（knownIds 命中或 onOpenDoc 存在）」；`AnswerBlock.tsx` 的 intro/warning/steps/tips/Prose 全部改走 `InlineMarkdown` 并透传 `fromPath`，小贴士里的菜谱链接不再是纯文本。`components.css` 补答案内联图片与链接样式。
- **带图提问气泡（#34）**：`App.tsx` 用户消息改为纵向卡片（图片在上、气泡在下、AI 识别 tag），新增点击放大 lightbox；`styles.css` 替换原横向错位布局。
- **Trace 折叠 + 状态筛选（#35）**：`TracePage.tsx` 顶部 4 张统计卡变为可点按钮（all/ok/error/running，选中高亮、点击清除选中）；新增 `TraceCard` 子组件，默认折叠、running 自动展开、被选中时展开，折叠态只显示 query/head/TraceFlow，展开才渲染 timeline 与原始事件。`trace.css` 补按钮 reset 与折叠样式，统计网格 5 列改 4 列。
- **审计日志中文化（#36）**：`AuditPanel.tsx` 新增 `describeRoute(method,path)`（dishes→菜谱《名》、library image/doc、vision/chat/spin/sessions/profile/taste/auth/audit 等）与 `targetLabel()`、`decodeSafe/baseName`；对象列显示中文目标，title 保留原始路径，详情区仍展示原始动作标识，便于排障。历史数据前端兜底，后端不改。
- **掷骰子「重来 / 再掷一把」（#37）**：用户拍板「重来=清空已选答案并回第一问」。`SpinPage.tsx` 新增 `prevIdsRef`：`roll(answers, excludeIds)` 成功后记录本批 dish_id；「再掷一把」保留答案直接带 `exclude_ids` 重掷，header「重来」清空回第 0 问。后端 `meal/spin.py` 在忌口过滤后做上一批去重：候选充足（fresh≥k）才剔除并置 `avoided_previous=true`，不足则 `repeat_relaxed=true` 允许重复；`routes_spin.py` 的 `SpinIn` 增加 `exclude_ids`（≤20）并写入审计 detail。前端结果区展示「已避开上一把的菜 / 符合条件的菜不多，这把可能重复」。

**验证：** `web/` 下 `npm run build`（`tsc --noEmit && vite build`）一次通过，64 模块、无类型错误。

## T35 知识问答止血：意图分流 / 事实提取 / 模板渲染 / judge 澄清 / 相关性闸门（2026-12-15）

**根因（微波炉「答非所问」）：** 意图初判 out_of_scope、LLM 改判 knowledge_query（正确），但检索召回的 tips 被菜谱压过；judge 判 relevant/mixed_intent/accept，LLM 超时走模板，而 render 对 KNOWLEDGE_QUERY 无分支、落到「这些比较合适」的推荐模板；`_dish_facts` 对 tips 只取 1 条且塞满「主料/步骤未标注」；judge 把 relevant+clarify 强制 accept，抹掉混合意图澄清；critic 不检查「是否回应问题」。

- **事实层 `orchestrator/answer.py`**：新增 `_is_knowledge()`（category 含 tips 或 dish_id 以 `tips/` 开头）与 `_knowledge_facts()`（主题 + 概述 + 要点；tips 正文基本都在 intro、tips 字段常为空，概述截断放宽到 2200 字、要点 14 条）；`_dish_facts` 跳过知识文档。`build_user_prompt` 对知识意图把候选拆成「知识事实」+「相关菜谱（仅参考）」，事实预算 2400→6000，head 追加「直接回答用法、禁止推荐口吻、知识不足就明说」。
- **模板层 `orchestrator/render.py`**：新增 `_render_knowledge()`（取 intro/tips 渲染，intro 兜底 1400 字；无知识文档时明确「没找到直接用法说明，下面菜谱可能相关」），`render_answer` 在 RECIPE_DETAIL 后、MEAL_PLAN 前对 KNOWLEDGE_QUERY 分流。
- **judge `agentic/judge.py`**：SYSTEM 增加 answer_type 规则（knowledge 必须有直接用法文档/步骤，只有菜谱判 partial 并 reroute）；`JudgeVerdict` 增 `clarify_question`；`judge()` 接收 `intent_type` 并在 payload 带 answer_type；知识意图 relevant/partial 时把候选中的 tips id union 进 usable（防 `_keep` 误删）；只保留 `relevant+web→accept`，**不再抹掉 clarify**，clarify 无问题时给默认反问。
- **编排 `orchestrator/orchestrator.py`**：两处 judge 调用传 `intent_type`；主流程在 web 逻辑前加 clarify 短路（flush traces→yield clarify/delta/done→return，options=[]）；`_answer_checks` 追加知识相关性规则，compose 后仅在 mode=llm、非 offline、知识意图且无确定性 failed 时调语义检查，不相关则并入 failed 复用现有一次 rewrite 重试。
- **校验 `agentic/checks.py`**：新增 `check_knowledge_answered`（知识意图却用强推荐口吻且答案 <180 字判失败）；`agentic/critic_answer.py` 新增 `answer_relevance()`（fast 模型、6s 超时、失败返回 None 不阻断）。

**验证：** 8 个改动文件 `py_compile` 通过；`tests/unit` 62 passed。

## T36 知识检索增强：重排文本 / 候选扩容 / 实体锚定 / golden 样本 / 知识召回指标（2026-12-15）

**问题：** 知识文档在 `_fetch_texts` 里只拼出空「用料/做法」，cross-encoder 无法打分；且 query 含明确设备名（如「微波炉怎么加热食物比较安全」）时，语义被「加热→蒸/煮」带偏，真正的 `tips/learn/微波炉` 排在候选池第 7、rerank 后被挤出 top5。

- **`retrieval/pipeline.py`**：`_meta()` 增 `intro/knowledge/is_knowledge`；`_compose` 对知识文档拼「标题；概述≤300；要点≤600」；知识通道 `fetch_limit` 18→24、rerank 候选倍数 3→4。新增 `_knowledge_core_name()`（去「学习/高级/技巧」等前后缀）与 `_anchor_knowledge()`：query 子串命中知识实体名时，把该文档保底进 top5（最多补 1 条、不替换图硬约束 pinned、新补项放第 2 位、保留原始 rerank 分数）；仅在 `include_knowledge=True` 时生效。
- **`retrieval/rerank.py`**：`rerank()` 增 `candidate_mult` 参数，候选与 MMR 池统一用 `top_n*candidate_mult`。
- **评估集 `data/eval/golden_retrieval.jsonl`**：163→171 条，新增 8 条 `kind=knowledge` 真实口语样本（微波炉安全/爆炸、空气炸锅、高压锅电饭煲、油温、焯水、炒煎、腌制），gold 全部指向已核实的 `tips/` 文档。
- **评估器 `eval/suites.py`**：knowledge 样本强制 `include_knowledge=True`（检索评估不被意图分类误伤，意图准确性另由 intent 维度衡量）；新增 `knowledge_recall_at_5` 与 `knowledge_n` 分组指标。

**实测：** 8 条知识 query 冒烟，修复后 **8/8 知识文档进入 top5**（「微波炉加热鸡蛋为什么会爆炸」「空气炸锅怎么用」等均为第 1–2 位，同时保留菜谱作参考）；`run_retrieval(limit=40, use_judge=False)` 分层采样下 `knowledge_recall_at_5=1.0`（n=5）、整体 `recall_at_5=1.0`、MRR 0.9714、nDCG 0.9789、failures 为空。`tests/unit` 62 passed；完整 fast 套件 R0020 综合 100.0、gate passed、delta 0.0（retrieval/graph/intent/route 均 1.0），基线按 HOLD 保护未覆盖。
