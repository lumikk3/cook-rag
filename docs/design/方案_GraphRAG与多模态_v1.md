# 方案：GraphRAG 深化与多模态图文检索（v1.1）

| 项 | 内容 |
|---|---|
| 版本 | v1.1（评审定稿，未开始编码） |
| 日期 | 2026-12-15（v1 初稿）／2026-12-15（v1.1 评审定稿） |
| 适用仓库 | `cook-rag`（E:\项目二\cook-rag） |
| 关联规格 | 规格书 3.5 / 8 / 9 / 10（GraphRAG）/ 15（评估） |
| 状态 | 设计定稿；收到「开始」指令后按第 9 章里程碑执行 |

---

## 0. 评审结论（2026-12-15）

两项待定项已确认，本文档据此定为 v1.1。**本文件只是设计定稿，尚未开始任何编码或建库操作。**

### 0.1 决策 D1：图关系类型统一改英文，并重建图库（已确认）

- **现状**：库内关系类型为中文——`用了` 3009 条、`属于分类` 393 条、`需要工具` 70 条。
- **决定**：统一为 `USES / NEEDS_TOOL / BELONGS_TO / USES_TECHNIQUE / HAS_FLAVOR / SUBSTITUTE_OF / ALIAS_OF`；`triples.jsonl` 同时保留 `rel_type`（英文，机器用）与 `relation_zh`（中文，人读、报告用）。
- **原因**：Neo4j 关系类型不能参数化，只能拼字符串并转义（现有 `ingest/graph.py::_esc`）；中文标识符在 Browser 可视化、导出与部分客户端里要加反引号；且本次本就要改抽取逻辑（新增技法/口味/替代、实体主键改 `norm`、tips 不入图），重建不可避免，「改英文」的增量成本≈0。
- **执行方式**：不引入 APOC，直接 `MATCH (n) DETACH DELETE n` 后按 4.7 重建；图是派生数据，可随时从语料重建，日志落 `data/graph_rebuild_<ts>.log`。
- **影响面**：`ingest/graph.py`、`graph/*`、`retrieval/channels.py` 及新增检索模块中的所有 Cypher 改用英文类型；`graph/verify.py` 增加「关系类型白名单」检查。

### 0.2 决策 D2：社区摘要分级生成——L1/L2 用 LLM，L0 用模板（已确认）

- **范围**：仅 L1（10–20 个）与 L2（3–8 个）调 fast 模型；L0 社区数量多、只用于下钻，继续用模板。
- **成本控制**：约 20–30 次调用，一次性；结果缓存到 `data/processed/community_summaries.json`（含 `model / prompt_version / ts`），重跑命中缓存不再计费；`--skip-llm` 可整体退回模板。
- **质量约束**：仍执行 4.5 的四条硬校验（≤150 字、≥2 个成员菜名、无非成员菜名、无数字+单位）；不合格重写 1 次，再不合格降级模板并标 `summary_degraded=true`，不计入 violation。
- **影响面**：`graph/summarize.py`、`scripts/build_graph.py`、`config/retrieval.yaml`（新增 `summary_llm_levels`）、`reports/` 的摘要违规统计口径。

### 0.3 执行状态

- 本文档定稿后进入 M0 待命；**在收到明确「开始」指令前，不写业务代码、不重建图库、不调用模型生成摘要**。
- 后续设计变更以 v1.x 追加（见文末「变更记录」），不覆盖已确认结论。

---

## 1. 背景与目标

### 1.1 一句话现状

图谱模块「建得出来、验得过、但线上几乎不参与决策」：离线抽取了 3483 条带证据的三元组，Neo4j 里也有数据，但在线只有一条「按食材名精确匹配 → 数共享食材个数」的 Cypher，社区与摘要在建图阶段算完就丢，没有入库、没有检索、没有进 prompt。

### 1.2 三个真实缺口

1. **图没进答案**：`orchestrator/answer.py` 的事实来源只有 `recipes.jsonl`，图证据从未进入上下文。所以即便图检索命中，用户也看不到、模型也用不上。
2. **图检索会空转**：`retrieval/channels.py::GraphRetriever` 在无实体时用整句问句去 `i.name IN $terms` 匹配节点，几乎必然 0 命中；`ingredient_substitute` 名义上开了图通道，实际 `_dispatch` 走的是 `list_substitutes`，绕开了通道计划。
3. **社区能力是半成品**：`graph/community.py` + `graph/summarize.py` 产出只写进校验 JSON，没有 `Community` 节点、没有摘要索引、没有全局检索；`config/retrieval.yaml` 的 `graph.max_hops / hop_decay / local_weight / global_weight / link_threshold / token 预算` 全部无人读取。

### 1.3 本方案目标

- **G1** 建一张「每条边都能指回 chunk 与原文」的异构图：7 类业务关系（含替代与别名）、5 类实体、社区层级。
- **G2** 在线实现实体链接 → 局部检索（约束求解 + 2 跳）/ 全局检索（社区摘要）/ 混合三种模式，按问句自动选路。
- **G3** 图证据（关系三元组、社区摘要）真正进入 prompt 与 trace，且遵守「事实与用量只认原文」的优先级规则。
- **G4** 新增多模态入口：图片 → 菜名/食材实体 → 复用既有路由与图约束 → 推荐；支持「这是什么菜」的视觉搜索与「这些食材能做什么」的约束推荐。
- **G5** 两套可复现评测（graph / vision）+ 消融实验 + 延迟预算，接入现有 `run_eval.py` 门禁。

### 1.4 非目标（明确不做）

- 不做视频理解（抽帧/转码/时序对齐成本高、边际收益低），仅在文档里留扩展位。
- 不做端到端多模态大模型微调（本机无 NVIDIA GPU，数据规模也不匹配）。
- 不做图像生成、菜谱配图生成。
- 不改 `common/models.py::Hit` 的字段（项目契约「字段不增不减」），新增信息一律挂在 `RetrievalResult` / `ToolResult.trace` 上。
- 不替换现有 bge-m3 文本检索与 bge-reranker 重排。

### 1.5 「做完了」的判定

1. 三条演示问句都能在链路页看到 `graph_link / graph_local / graph_global` 三类 trace，且回答里出现图证据；
2. 「有五花肉和土豆、不吃辣」这类集合约束问句，返回结果 100% 不含辣/猪肉冲突；
3. 上传一张库内菜品图，能给出菜名 + 置信度 + 详情；上传「鸡蛋+番茄」图，能走图约束推荐 3–5 道；
4. `run_eval --only graph,vision` 全绿，消融数据显示图通道相对关闭态 `recall@5` 提升 ≥ 0.02，否则默认降权；
5. 关掉 Neo4j（`docker compose stop neo4j`）后系统仍能回答，trace 标注 `graph_backend=memory`。

---

## 2. 现状诊断（含实测）

### 2.1 运行时现状（2026-12-15 实测）

| 依赖 | 端口 | 状态 | 数据规模 |
|---|---|---|---|
| Milvus | 19530 | 可连通 | 集合 `rag_recipes_v1` |
| Elasticsearch | 9200 | 可连通 | `recipes_v1` 2962 块、`recipes_v1_names` 393 |
| Neo4j | 7687 / 7474 | 可连通 | 393 Dish、1035 Ingredient、11 Category、11 Tool；边 3472 条 |
| Redis / Postgres | 6379 / 5432 | 可连通 | 会话摘要 / 口味画像 |

注意：Docker Desktop 不常驻时（本次排查中曾出现），整条图通道会连接失败并降级为空，日志 `graph_search_failed`，检索仍能出结果——这正是 G2 要加「内存后端」的原因。

### 2.2 建图存在两条口径，且互相不一致

| 路径 | 入口 | 是否排除 tips | Dish 数 | 边数 |
|---|---|---|---|---|
| 旧路径（当前库） | `ingest/graph.py::extract_triples`，被 `ingest/indexer.py` 调用 | 否 | 393 | 3472 |
| 新路径（校验用） | `graph/extract.py::extract_all` → `triples.jsonl` | 是（19 条 tips） | 374 | 3483 |

同一个项目里两套抽取逻辑、两套计数，`verify.py` 只校验 milvus/neo4j/es 的 dish_id 集合，掩盖了这个差异。**本方案统一到一套（`graph/extract.py` v2），tips 不再建 Dish 节点。**

### 2.3 在线图检索的五个具体问题

1. 只查 `Ingredient` 与 `用了`：`需要工具`、`属于分类`、替代关系全用不上；
2. 无实体时 `terms=[query]` 做精确匹配 → 空转；
3. 打分只有 `count(shared)`，没有跳数、没有边权、没有 IDF，通用调料（盐/油）直接把分数拉平；
4. 图命中直接进 RRF 参与打分，和图证据进 prompt 形成「双重计权」，与规格 10.9「图只决定候选是否进入，不影响分数」相反；
5. 社区、摘要、`max_hops / hop_decay / link_threshold` 全部未接线。

### 2.4 多模态现状

- 后端只有文本 `/chat`（`api/routes_chat.py:64`），前端无上传按钮，`web/src` 无 `FormData` / `type="file"`；
- 语料侧：`HowToCook` 下 355 张图（jpg 214 / jpeg 96 / png 42 / webp 3，共 108 MB），**353 张可映射到 dish_id，覆盖 179 道菜**（单菜 1–16 张）；393 道菜谱里 195 道无图；
- 本机无 NVIDIA GPU；项目依赖已含 `sentence-transformers`（自带 torch），可跑 CPU 图像编码；
- **VLM 可用性已验证**：现有 OpenAI 兼容接口（`.env` 的 `LLM_API_BASE` + `LLM_MODEL_FAST`）接受 `image_url` 内容并正确回答，说明不必新增视觉服务。

### 2.5 顺带发现的三个缺陷（本方案一并修）

1. `eval/suites.py::run_retrieval` 调用 `plan_channels(..., query=...)`，而 `agentic/router.py::plan_channels` 没有 `query` 参数 → 检索评测当前会 `TypeError`；
2. `tools/substitute.py` 忽略通道计划与过滤条件，图通道拿不到实体；
3. `eval/graph.py` 已被 `eval/suites.py` 取代（`eval/__init__.py` 明确说明），但 `使用说明.md` 仍把它的 1.0 当作「图谱检索准确率」，口径失真。

---

## 3. 总体架构

### 3.1 分层

```
                 ┌────────────── 入口层 ──────────────┐
   文本问句 ────► │  api/routes_chat.py  /chat (SSE)   │
   菜品图片 ────► │  api/routes_vision.py /vision/search│
                 └───────────────┬────────────────────┘
                                 ▼
                 ┌──────────── 编排层 ────────────────┐
                 │ orchestrator: 意图 → 路由 → 检索     │
                 │  → judge/critic → 生成 → 检查       │
                 │ vision.understand: 图 → 实体        │
                 └───────────────┬────────────────────┘
                                 ▼
        ┌──────────────── 检索层（并行三/四通道）────────────────┐
        │ vector(Milvus) │ keyword(ES) │ graph(local/global)     │
        │                │             │  ├ link（实体链接三级）  │
        │                │             │  ├ local（约束+2跳）     │
        │                │             │  └ global（社区摘要）    │
        └───────────────────────┬───────────────────────────────┘
                                ▼
                  融合(RRF) → 结构化过滤 → 重排 → 预算裁剪
                                ▼
                 answer.py：原文片段 + 图证据 + 社区摘要
```

### 3.2 两条请求时序

**A. 文本问句（以「有五花肉和土豆、不吃辣能做什么」为例）**

1. 意图 `recipe_recommend`，实体 `ingredients=[五花肉,土豆]`、`exclusions=[辣]`；
2. `plan_channels` → `graph_mode=local`；
3. `graph_link`：两次词典命中（都是已知食材），无需向量/LLM；
4. `graph_local`：约束求解（含五花肉、土豆，排除辣味菜）+ 2 跳补工具/技法；
5. 三路 RRF → 后置过滤（忌口、类目）→ rerank top5 → 图证据裁剪到预算；
6. 生成：`[原文片段]` 给用料步骤，`[图证据]` 给「五花肉—用了—土豆」这类关系；回答里点名「你说的两样正好同菜」。

**B. 图片问句（上传一张番茄炒蛋图）**

1. `vision.encode`：Chinese-CLIP 图向量；
2. `vision.clip`：图-图检索 top5，top1=0.91、margin=0.07 → 高置信；
3. `vision.vlm`（可选）：抽「鸡蛋、番茄、葱花」；
4. `vision.fuse`：菜名命中 `vegetable_dish/西红柿炒鸡蛋` → 生成 `IntentResult(recipe_detail, dish_name=…)`；
5. 复用既有链路：`_resolve_dish_ids` 精确命中 → `get_recipe_by_id`；
6. 回答附证据图 + 「我看像西红柿炒鸡蛋，像不像？」；用户说「不像」→ 走候选澄清。

### 3.3 四条设计原则

1. **证据优先**：任何图节点/边/摘要缺 `chunk_id` 或 `evidence` 一律不入库；prompt 里图证据不得提供新的数字。
2. **模板 Cypher**：所有查询参数化、关系白名单化，禁止 LLM 写 Cypher。
3. **降级不静默**：Neo4j 不可用 → 内存后端；VLM 不可用 → CLIP-only；CLIP 未装 → 纯文本并明确告知；每次降级写 trace 与日志。
4. **单一配置入口**：所有开关按现有规矩进 `settings.py`（业务代码禁止 `os.getenv`）。

---

## 4. 图数据准备模块

### 4.1 Schema

新增 `src/cookrag/graph/schema.py`（常量唯一来源：标签、关系、属性、白名单、版本号）。

**节点**

| 标签 | 主键 | 属性 | 说明 |
|---|---|---|---|
| `Dish` | `dish_id` | name, display_name, category[], is_dish, time_minutes, difficulty, servings, source_path, sha256 | 只收真菜；tips 不进图 |
| `Ingredient` | `norm` | name, display, aliases[], is_common | `norm` 为归一键，`name` 为展示名 |
| `Tool` | `name` | — | 11 个（烤箱/高压锅…） |
| `Technique` | `name` | — | 炒/炖/蒸/煮/炸/煎/烤/焖/烧/拌/腌/卤/烩 |
| `Category` | `name` | — | 与 HowToCook 目录一致，11 个 |
| `Flavor` | `name` | — | 辣/酸甜/清淡/重口/鲜 |
| `Community` | `community_id` | level, summary, member_count, degraded, built_at, algo_version | L0/L1/L2 |

**关系**

| 关系 | 起点→终点 | 属性 |
|---|---|---|
| `USES` | Dish→Ingredient | amount, unit, group, weight, chunk_id, evidence |
| `NEEDS_TOOL` | Dish→Tool | chunk_id, evidence |
| `BELONGS_TO` | Dish→Category | chunk_id, evidence |
| `USES_TECHNIQUE` | Dish→Technique | chunk_id, evidence, step_index |
| `HAS_FLAVOR` | Dish→Flavor | chunk_id, evidence |
| `SUBSTITUTE_OF` | Ingredient→Ingredient | ratio, note, source(corpus/curated), chunk_id, evidence |
| `ALIAS_OF` | Dish→Dish | source_path, evidence |
| `HAS_MEMBER` | Community→Dish | — |
| `PARENT_COMMUNITY` | Community(L0/L1)→Community(L1/L2) | — |

**约束与索引**（`Neo4jWriter.init_schema` 幂等创建）

```cypher
CREATE CONSTRAINT dish_id  IF NOT EXISTS FOR (d:Dish)       REQUIRE d.dish_id IS UNIQUE;
CREATE CONSTRAINT ing_norm IF NOT EXISTS FOR (i:Ingredient) REQUIRE i.norm IS UNIQUE;
CREATE CONSTRAINT tool_name IF NOT EXISTS FOR (t:Tool)      REQUIRE t.name IS UNIQUE;
CREATE CONSTRAINT tech_name IF NOT EXISTS FOR (k:Technique) REQUIRE k.name IS UNIQUE;
CREATE CONSTRAINT cat_name  IF NOT EXISTS FOR (c:Category)  REQUIRE c.name IS UNIQUE;
CREATE CONSTRAINT flav_name IF NOT EXISTS FOR (f:Flavor)    REQUIRE f.name IS UNIQUE;
CREATE CONSTRAINT comm_id   IF NOT EXISTS FOR (m:Community) REQUIRE m.community_id IS UNIQUE;
CREATE INDEX ing_name      IF NOT EXISTS FOR (i:Ingredient) ON (i.name);
CREATE INDEX comm_level    IF NOT EXISTS FOR (m:Community)  ON (m.level);
```

**关系类型改英文的理由（决策 D1，已确认）**：中文关系类型不能用参数传入，只能拼字符串并转义（现有 `_esc()`），新增关系越多这类拼接越容易出错；中文标识符在 Cypher、可视化与导出工具里都需反引号；且当前库与抽取逻辑本次都要改，重建成本≈0。JSONL 里同时保留 `rel_type`（英文，机器用）与 `relation_zh`（中文，人读）。

**迁移方式**：不引入 APOC，`scripts/build_graph.py --rebuild` 先清空图库再重建；重建前后对比计数写入 `reports/graph_build_<ts>.json`，校验口径见 4.8。

### 4.2 抽取规则 v2（`graph/extract.py`）

统一产物：`data/processed/triples.jsonl`（每行一条边，含 `rel_type / relation_zh / head / head_type / tail / tail_type / dish_id / chunk_id / evidence / props / extractor_version`）。

| 关系 | 来源 | 规则 | 预期规模 | 失败处理 |
|---|---|---|---|---|
| `USES` | `ingredients[]` | 每条用料一条边；props 带 amount/unit/group；evidence 取 `raw` | ≈3000 | 缺 raw 用「名称+用量」拼；仍空则丢 |
| `NEEDS_TOOL` | `tools[]` | 工具名建边；chunk 取 `dish_card`（缺失时 `ingredient_block`） | ≈76 | 无 chunk 丢 |
| `BELONGS_TO` | `category[]` | 每个类目一条边；evidence 用 `display_name` | ≈374 | 同上 |
| `USES_TECHNIQUE` | `steps[].action` | 动词表命中即建边，每菜每技法去重；evidence 为该步原文；chunk 取 `step_block` | ≈900–1400 | 无 step chunk 丢 |
| `HAS_FLAVOR` | `intro` / `tips` / `steps` | 口味词表命中，evidence 取命中句（截 120 字） | ≈200–400 | 命中句为空则丢 |
| `SUBSTITUTE_OF` | `ingredients[].raw` 的 `（替代：A 12 g + B 3 g）`；`tips` 的「A 用 B 代替 / 没有 A 用 B / 把 A 换成 B」 | 内联替代直接解析成分与用量；tips 句**必须恰好出现两个已知食材名且方向可判**才建边，方向不明计入 `skipped` 并写报告 | 内联 3 条 + tips 约 30 条 → 预计 30–60 条 | 判不准不建边，禁止猜测 |
| `ALIAS_OF` | 同 `display_name` 的多个 dish_id | 取 `source` 顺序第一个为 canonical，其余指向它；evidence 记两条源路径 | 红烧肉 4 版、酸梅汤 2 版等 | — |

**硬规则**：缺 `chunk_id` 或 `evidence` 的边一律丢弃，日志记录 `total / kept / dropped`；`tips/*` 语料不建 Dish 节点（与 393→374 的口径统一）。

### 4.3 实体归一（新增 `graph/normalize.py`）

- 归一动作：全半角统一、去空格、去括号注释（「生抽（或酱油）」→「生抽」）、常用别名映射（`食用油/油`、`食盐/盐`、`白砂糖/白糖`）。
- **不合并**语义不同项（`生抽/老抽/酱油`、`淀粉/玉米淀粉/土豆淀粉` 保留独立，用 `aliases` 关联）。
- 每次合并写 `data/processed/merges.jsonl`（`from / to / rule / count / ts`），支持按文件回滚（规格 10.4 的 merge_log）。
- 归一结果写回 `Ingredient.norm`；`aliases` 用于实体链接的最长匹配词典。

### 4.4 社区发现（改造 `graph/community.py`）

现状问题：共享「盐/油」把 343 道菜连成一坨，社区无信息量。改法：

1. **停用词**：`df/N > 0.20` 的食材标记 `is_common=true`（预计 10–20 个：盐、油、水、糖、生抽、葱、姜、蒜、料酒…），`USES` 边保留但不参与社区连边；
2. **边权**：`w(a,b) = Σ_{shared} log(N/df) / sqrt(deg(a)·deg(b))`；工具共享边权重 `0.5 × log(N/df_tool)`；
3. **聚类**：沿用确定性贪心模块度（固定节点序、`max_passes=12`），`gamma ∈ {0.6, 0.8, 1.0}` 各跑一次，取模块度最高且最小社区成员 ≥4 的一组；失败兜底连通分量；
4. **稳定性**：`community_id = sha256(sorted members)[:12]`（不变）；
5. **验收口径**：社区数 8–20，最大社区占比 < 60%，模块度 > 0.25，两次运行 ID 完全一致。

### 4.5 社区摘要（改造 `graph/summarize.py`）

**分级策略（决策 D2，已确认）**：

| 层级 | 数量 | 生成方式 | 理由 |
|---|---|---|---|
| L2 | 3–8 | LLM（fast） | 全局检索的主要入口，决定「概览」质量 |
| L1 | 10–20 | LLM（fast） | 全局检索下钻的第一层，需要人话描述 |
| L0 | 数十个 | 模板 | 数量多、只用于下钻与校验，性价比低 |

- **生成**：prompt 给「成员菜名 + Top 食材 + 代表菜（按度中心性取 3 道）」，输出 JSON `{summary, key_dishes[], key_ingredients[]}`；结果缓存到 `data/processed/community_summaries.json`（字段含 `community_id / level / summary / model / prompt_version / ts`），重跑命中缓存不重复调用；`--skip-llm` 时全部退回模板。
- **四条硬校验**：
  1. ≤150 字；
  2. 至少点名 2 个成员菜名（最长优先匹配 + 掩码，避免「炒鸡蛋」⊂「西红柿炒鸡蛋」误判）；
  3. 不出现成员外的菜名或食材；
  4. **新增**：不出现数字+单位（`\d+\s*(g|ml|克|毫升|分钟)`），防止摘要里冒出用量。
- 不合格重写 1 次，仍不合格 → 模板兜底并标 `summary_degraded=true`，不计入 violation。
- 每条摘要附 `evidence_ids`（代表菜的 chunk_id），供前端「点摘要看原文」。
- 成本与口径：一次构建约 20–30 次调用；`reports/graph_build_<ts>.json` 记录 `llm_calls / cache_hits / degraded / violations`。

### 4.6 写库与幂等（改造 `ingest/graph.py`）

- 从 `ingest/indexer.py` 拆出图写入，统一由 v2 抽取结果驱动；`index_recipe` 只负责 Milvus/ES。
- 幂等策略：`MERGE (d:Dish {dish_id})` 后，先删除该菜**自有**的关系（`DETACH DELETE d` 会把社区关系也删掉，改为按关系删除）：

```cypher
MATCH (d:Dish {dish_id:$id})-[r:USES|NEEDS_TOOL|BELONGS_TO|USES_TECHNIQUE|HAS_FLAVOR]->()
DELETE r;
```
- 实体节点用 `MERGE (e:Ingredient {norm:$norm}) SET e.name=$name, e.aliases=$aliases`，不再用 `name` 做全局合并键（避免工具/食材同名打架）。
- 迁移：Neo4j 不支持原地重命名关系类型（未装 APOC），因此 **D1（英文关系）+ schema v2 + 实体主键改 `norm`** 合并为一次重建：`scripts/build_graph.py --rebuild` 先 `MATCH (n) DETACH DELETE n`，再按新 schema 全量写入；重建前可 `neo4j-admin` 或 `CALL apoc.export` 之外的方式导出旧图做快照（可选），日志落 `data/graph_rebuild_<ts>.log`。

### 4.7 构建入口与产物

新增 `scripts/build_graph.py`：

```
python scripts/build_graph.py --rebuild            # 抽取→归一→写库→社区→摘要→校验
python scripts/build_graph.py --only extract       # 只出 triples.jsonl
python scripts/build_graph.py --only community     # 社区+摘要（不写库）
python scripts/build_graph.py --skip-llm           # 摘要走模板
```

产物清单：

| 产物 | 路径 | 用途 |
|---|---|---|
| 三元组 | `data/processed/triples.jsonl` | 内存后端 / 校验 / 溯源 |
| 合并日志 | `data/processed/merges.jsonl` | 回滚 |
| 社区结构 | `data/processed/communities.json` | 内存后端 / 摘要评测 |
| 摘要缓存 | `data/processed/community_summaries.json` | L1/L2 的 LLM 摘要与元信息（决策 D2） |
| 摘要向量 | `data/index/community_vectors.npz` | 全局检索（含 model/dim 元信息） |
| 构建报告 | `reports/graph_build_<ts>.json` | 计数、跳过项、耗时 |

### 4.8 校验（扩展 `graph/verify.py`）

| 检查项 | 门槛 |
|---|---|
| 无源边（缺 chunk_id 或 evidence） | = 0 |
| 替代边 evidence 与原文逐字匹配（抽 20 条） | 20/20 |
| tips 未进入 Dish | = 0 |
| 每个 Dish 恰好属于 1 个 L0 社区 | 100% |
| L2 社区数 | 3–8 |
| 最大社区占比 | < 60% |
| 社区 ID 两次运行一致 | 是 |
| 摘要违规（非成员菜名 / 数字用量） | = 0 |
| 关系类型全部命中白名单（决策 D1） | 100% |
| L1/L2 摘要均为 LLM 或显式标记降级（决策 D2） | 100% |
| 图库与 triples.jsonl 边数一致（±0） | 是 |

---

## 5. 在线图检索模块

### 5.1 实体链接（新增 `retrieval/graph_link.py`）

```python
@dataclass
class LinkedEntities:
    ingredients: list[str]   # norm
    tools: list[str]
    techniques: list[str]
    categories: list[str]
    flavors: list[str]
    unresolved: list[str]
    method: dict[str, str]   # 每个命中词 → alias|vector|llm
```

三级兜底（规格 10.7）：

1. **词典最长匹配**：`Ingredient.name + aliases + norm` 建成 Trie/长词优先表，对 query 做最长匹配（先掩掉已命中的片段，避免「土豆」命中「土豆淀粉」子串误配）；命中即定级 `alias`。
2. **向量近邻**：未命中的 2–4 字候选片段，用预计算的 `data/index/entity_vectors.npz`（bge-m3 编码的实体名向量，构建期生成）算余弦，取 top3，阈值 0.88。
3. **LLM 判别**：仅当 1、2 都空、非 offline、且 `graph.link_llm=true` 时，把 query + top3 候选给 fast 模型判 `is/not/none`，单次超时 800ms，一轮最多 1 次调用。
4. 全部落空 → `LinkedEntities` 为空，**图通道直接 off**（不再用整句问句查询），trace 记 `graph_link: none`。

实体表来源：Neo4j 可用→查图；不可用→从 `triples.jsonl` 现建缓存（进程内 LRU，5 分钟）。

### 5.2 局部检索（新增 `retrieval/graph_local.py`）

**模板 1：约束求解（含/不含、工具、技法、类目）**

```cypher
MATCH (d:Dish {is_dish:true})-[u:USES]->(i:Ingredient)
WHERE i.norm IN $include
  AND NOT EXISTS { MATCH (d)-[:USES]->(x:Ingredient) WHERE x.norm IN $exclude }
  AND (size($tools) = 0 OR EXISTS { MATCH (d)-[:NEEDS_TOOL]->(t:Tool) WHERE t.name IN $tools })
  AND (size($techs) = 0 OR EXISTS { MATCH (d)-[:USES_TECHNIQUE]->(k:Technique) WHERE k.name IN $techs })
  AND (size($cats)  = 0 OR EXISTS { MATCH (d)-[:BELONGS_TO]->(c:Category)  WHERE c.name IN $cats })
RETURN d.dish_id AS dish_id,
       count(DISTINCT i) AS shared,
       collect(DISTINCT i.name)[..5] AS matched,
       sum(coalesce(u.weight, 1.0)) AS w
ORDER BY shared DESC, w DESC
LIMIT $k
```

**模板 2：两跳（最多三跳）扩展**

```cypher
MATCH p = (i:Ingredient {norm:$seed})-[:USES]-(d:Dish {is_dish:true})-[r]->(e)
WHERE type(r) IN $whitelist
RETURN d.dish_id AS dish_id, type(r) AS rel,
       coalesce(e.name, e.dish_id) AS tail,
       r.chunk_id AS chunk_id, r.evidence AS evidence,
       length(p) AS hops
ORDER BY hops ASC
LIMIT $k
```

**打分**

- 三元组证据分：`score = hop_decay[hops-1] × edge_weight`（`hop_decay=[1.0,0.7,0.5]`，`edge_weight` 取 `USES.weight` 或 1.0）；
- 菜候选分：`dish_score = Σ_seed hop_decay × 1.0 / sqrt(len(include))`，再与模板 1 的 `shared` 归一后相加；
- 取前 50 条三元组做证据、前 50 道菜做候选（`graph.local_top_k`）。

**白名单**：`USES / NEEDS_TOOL / USES_TECHNIQUE / BELONGS_TO / HAS_FLAVOR`；`ALIAS_OF` 不扩（否则一菜连出半库），`SUBSTITUTE_OF` 单独走模板 3。

**模板 3：替代**

```cypher
MATCH (a:Ingredient)-[s:SUBSTITUTE_OF]->(b:Ingredient)
WHERE a.norm IN $terms OR a.name IN $terms
RETURN a.name AS src, b.name AS dst, s.ratio AS ratio, s.note AS note,
       s.chunk_id AS chunk_id, s.evidence AS evidence
LIMIT $k
```

**模板 4：给指定菜取证据（进 prompt 用）**

```cypher
MATCH (d:Dish)-[r:USES|NEEDS_TOOL|USES_TECHNIQUE|BELONGS_TO|HAS_FLAVOR]->(e)
WHERE d.dish_id IN $dish_ids
RETURN d.dish_id AS dish_id, type(r) AS rel,
       coalesce(e.name, e.dish_id) AS tail,
       r.chunk_id AS chunk_id, r.evidence AS evidence
LIMIT $k
```

### 5.3 全局检索（新增 `retrieval/graph_global.py`）

- **触发**：无实体（或实体不足）且含概览词 `哪些|有什么|都有啥|有啥|适合|推荐一桌|搭配|随便搭|一桌菜|几菜几汤`。
- **流程**：query 向量 → 与 L2 摘要向量（`community_vectors.npz`）余弦 → top2–3 个方向 → 每个方向下比 L1 取 4–6 个 → 需要细节时下钻 L0，取成员菜（总上限 8 道）。
- **权重**：`dish_score = 0.6×sim_L2 + 0.3×sim_L1 + 0.1×norm(member_count)`；不做全库摘要扫描（避免延迟打穿）。
- **返回**：`CommunityEvidence`（summary、community_id、代表菜、成员数、evidence_ids）+ 候选 dish。
- 降级：向量文件缺失 → 用摘要文本做 bge-m3 实时编码（≤20 条，一次性缓存）；仍失败 → global 关闭，回退 local/向量。

### 5.4 路由（改造 `agentic/router.py`）

`ChannelPlan` 增加 `graph_mode`：

```python
@dataclass
class ChannelPlan:
    channels: list[str]
    graph_mode: str = "off"   # off | local | global | hybrid
    reason: str = ""
    uncertain: bool = False
    target: str = "knowledge"
```

判定表：

| 条件 | graph_mode | 示例 |
|---|---|---|
| `recipe_detail` 且菜名精确命中 | off | 「红烧肉怎么做」 |
| 有食材/工具/技法实体（推荐、知识、替换） | local | 「有五花肉和土豆、不吃辣」 |
| 无实体 + 概览词（推荐、配餐） | global | 「哪些菜适合带饭」 |
| 有实体 + 概览词 | hybrid | 「家里有鸡蛋，适合做哪些快手菜」 |
| `ingredient_substitute` | local（仅模板 3） | 「没有蚝油用什么代替」 |
| `meal_plan` | hybrid | 「一周三餐、少油」 |
| 纯技法知识、`portion_calc`、闲聊、`out_of_scope` | off | 「油温怎么判断」「3 人份红烧肉」 |
| 意图不确定（conf<0.55 / unclear） | hybrid，但不降低实体门槛 | — |
| judge 判 `route_wrong` 后 reroute | 仅当有实体或概览词才加 graph | — |

同时修：`fallback_plan` 不再无条件把 graph 加回来；`plan_channels` 签名与 `suites.py` 调用对齐（去掉不存在的 `query` 参数或补上）。

### 5.5 融合、预算与生成

**融合（改造 `retrieval/pipeline.py`）**

1. graph 产出的菜进入「候选并集」，与 vector/keyword 命中一起去重；
2. graph **不参与 RRF 打分**（避免双重计权）；RRF 只用 vector/keyword 的排名；graph 命中通过 `pinned` 机制保底；
3. `pinned` = 满足硬约束（含 A 不含 B、工具/技法/类目）的菜；rerank 后若 top5 中 `pinned` 少于 2 道，则按 graph 分补齐到 2 道；
4. `RetrievalResult` 新增字段（不动 `Hit`）：

```python
graph_mode: str = "off"
graph_evidence: list[Evidence] = []      # 复用 models.Evidence（当前是死代码）
graph_stats: dict = {}                   # link/local/global 条数与耗时
pinned: list[str] = []
```

**预算裁剪**：`evidence_token_budget=1200`（约 1600 汉字）、`summary_token_budget=800`（约 1100 汉字）；按整条证据截断（不截半句），排序按 `score` 降序。

**生成（改造 `orchestrator/answer.py`）**：prompt 固定三段，并写死优先级：

```
[原文片段]  …（事实与用量只认这里）
[图证据]    五花肉 用了 土豆；土豆炖五花肉 需要 炖锅（来源：土豆炖五花肉 的用料块）
[社区摘要]  本社区共 12 道菜，代表菜有…（仅用于概览与排序，不作为事实依据）
规则：三类证据冲突时以 [原文片段] 为准；图证据只说明关系，不得提供新的数字。
```

图证据的 `dish_id` 同步进 citations（`source=kb`），前端可点开原文。

**trace**：新增 `graph_link`（命中词与方式）、`graph_local`（候选数、跳数分布、耗时）、`graph_global`（命中的 L2/L1、覆盖菜数）、`graph_budget`（裁剪前后 token/字符数）。

### 5.6 双后端（新增 `retrieval/graph_store.py`）

```python
class GraphStore(Protocol):
    def local_search(self, linked: LinkedEntities, filters: Filters, k: int) -> LocalResult: ...
    def global_search(self, query_vec: list[float], k: int) -> GlobalResult: ...
    def evidence_for(self, dish_ids: list[str], limit: int) -> list[Evidence]: ...
    def substitutes(self, terms: list[str], k: int) -> list[Evidence]: ...
    def stats(self) -> dict: ...
```

- `Neo4jGraphStore`：上述 Cypher；
- `MemoryGraphStore`：启动时读 `triples.jsonl` + `communities.json` 建邻接表、倒排（食材→菜）、社区成员表，纯 Python 实现同样语义；
- 探测：初始化时 `driver.verify_connectivity()` 2s 超时；失败切内存并打 `graph_backend=memory`（写 trace 与日志，不静默）；
- 差异：内存后端不支持 Cypher 任意组合，但覆盖本方案 5 个模板；社区全局检索语义一致。

### 5.7 性能预算

| 阶段 | p95 目标 | 上限 |
|---|---|---|
| 实体链接（词典） | ≤5ms | 20ms |
| 实体链接（含向量/LLM 兜底） | ≤120ms | 400ms |
| 局部检索（50 条边） | ≤80ms | 200ms |
| 全局检索（20 个摘要） | ≤60ms | 200ms |
| 图通道合计 | ≤150ms | 300ms（沿用单通道 3s 超时兜底） |

---

## 6. 多模态图文检索模块

### 6.1 能力定义

| 用例 | 输入 | 输出 | 走哪条链 |
|---|---|---|---|
| U1 这是什么菜 | 成品图 | 菜名 + 置信度 + 详情 + 证据图 | CLIP 图-图 → 精确 dish / 澄清 |
| U2 这些食材能做什么 | 食材图 / 切配图 | 3–5 道推荐 + 理由 | VLM 抽食材 → 图约束（含/不含） |
| U3 图 + 文字混合 | 图 + 「少油、两个人」 | 带约束的推荐 | VLM 实体 + 文本约束合并 |

明确不做：视频、菜谱配图生成、人物/场景识别、开放式「世界名菜」识别（闭集 179 类，超出范围要拒答或澄清）。

### 6.2 数据准备

`data/processed/images.jsonl`（新增脚本 `scripts/build_vision_index.py` 生成）：

```json
{"image_id":"img_9f2c1a","dish_id":"vegetable_dish/西红柿炒鸡蛋/西红柿炒鸡蛋",
 "rel_path":"dishes/vegetable_dish/西红柿炒鸡蛋/1.jpeg","kind":"finished",
 "width":1280,"height":960,"bytes":184320,"sha256":"…","quality":"ok"}
```

- `kind` 判定：文件名/位置无法可靠区分时，取「该菜目录下第一张」为 `finished`，其余 `step`；提供 `data/processed/image_overrides.json` 手工修正；
- 去重：同 `sha256` 只留一张；<300px 丢弃；损坏图丢弃并计数；
- 覆盖缺口：179/374 道菜有图（约 48%），无图菜只能走文本——**UI 与文档必须明示**「图库覆盖 179 道」。

`data/processed/image_captions.jsonl`（可选，但强烈建议）：

```json
{"image_id":"img_9f2c1a","dish_guess":"西红柿炒鸡蛋","visible_ingredients":["鸡蛋","番茄","葱"],
 "cooking_clues":["家常炒制","芡汁较少"],"caption":"金黄鸡蛋配红亮番茄，家常炒制…",
 "model":"mimo-v2.6-flash","prompt_version":"cap-v1","ts":"…"}
```

成本估算：179 张 × 约 600 token ≈ 11 万 token，一次性，落盘缓存，不重复花钱。

### 6.3 索引

**Milvus 新集合 `rag_dish_images_v1`**（不动文本集合）

| 字段 | 类型 | 说明 |
|---|---|---|
| `image_id` | VARCHAR(128) PK | `img_<sha1前12>` |
| `dish_id` | VARCHAR(512) | 与三库对齐 |
| `kind` | VARCHAR(32) | finished / step |
| `path` | VARCHAR(1024) | 相对仓库路径 |
| `caption` | VARCHAR(65535) | VLM 描述（可空） |
| `embedding` | FLOAT_VECTOR(512) | Chinese-CLIP ViT-B/16，HNSW + COSINE（M16 / efC200） |

**ES 新索引 `recipe_images_v1`**：镜像图片元数据 + `caption`（ik 分词），支持「文字找图」（如「红色汤菜」→ 图）。独立索引，不改现有 `recipes_v1` mapping，避免重灌 2962 块。

### 6.4 编码器

- 首选 `OFA-Sys/chinese-clip-vit-base-patch16`（中文图文对齐好、512 维、CPU 可跑），权重经 `scripts/download_models.py` 拉到 `models/chinese-clip-vit-base-patch16`；
- CPU 单张编码约 80–150ms（ViT-B/16，224×224 预处理）；179 张建库一次约 20–30s；
- 备选 `RemoteEncoder`（任意兼容 CLIP 接口），配置 `vision.encoder=local|remote`；
- 预处理：等比缩放短边 224 → 中心裁剪 → 归一化；原图保留用于证据展示。

### 6.5 理解与决策（`vision/understand.py`）

```python
@dataclass
class VisionResult:
    dish_candidates: list[dict]   # [{dish_id,name,score,image_path}]
    ingredients: list[str]        # 归一后的食材 norm
    is_food: bool
    confidence: float
    method: str                   # clip | vlm | hybrid | none
    notes: list[str]
```

三级决策（阈值先给初值，M4 用 golden 集校准）：

| 档位 | 判定 | 动作 | 话术 |
|---|---|---|---|
| 高 | CLIP top1 ≥ 0.86 且 margin(top1-top2) ≥ 0.04 | 定论菜名 | 「我看像 X，像不像？」+ 详情 |
| 中 | 0.70 ≤ top1 < 0.86 或 margin 小 | VLM 抽菜名/食材；两路一致才定论，否则给 2–3 候选 | 「可能是 A 或 B，你点一个？」 |
| 低 | top1 < 0.70 且 VLM 不确定/不可用 | 澄清 | 「这张图我认不准，能说下是什么菜或用了什么食材吗？」 |
| 越界 | VLM `is_food=false` 或含人物 | 拒答 + 删除上传文件 | 「这张图不是菜品/不方便识别」 |

VLM 抽取 prompt 要求严格 JSON：

```json
{"is_food": true, "dish_candidates": ["西红柿炒鸡蛋", "番茄炒蛋"],
 "ingredients": ["鸡蛋", "番茄", "葱"], "cooking_clues": ["家常炒制"],
 "confidence": 0.78, "refusal_reason": ""}
```

解析失败 → 重试 1 次（换更短 prompt）→ 仍失败则只用 CLIP，`method="clip"`。

### 6.6 与图/管道的咬合（关键设计）

图片不新建一套问答系统，而是**作为实体抽取器**接入现有编排：

- 认出菜名 → 合成 `IntentResult(type=recipe_detail, dish_name=…)` → 精确命中 `get_recipe_by_id`，图通道 off（与文本问法完全同路）；
- 认出食材 → 合成 `IntentResult(type=recipe_recommend, ingredients=[…])` → `graph_mode=local` → 模板 1 约束求解（叠加用户画像里的忌口）→ 3–5 道 + 「图里看到鸡蛋、番茄」的理由；
- 用户追问替换 → 模板 3（`SUBSTITUTE_OF`）→ 证据同时指回图片与原文；
- 若识别出的食材不在语料（如「秋葵」），`unresolved` 记录并在回答里说明「秋葵库里没有，我按鸡蛋和番茄推荐」。

trace 顺序：`vision.encode → vision.clip → vision.vlm → vision.fuse → route → graph_link → graph_local → retrieve → rerank`，链路页可直接看到图片路径与阈值判定。

### 6.7 API 与前端

- `POST /v1/vision/search`（multipart：`file` 必填，`text`/`session_id`/`user_id` 可选）→ SSE，事件协议复用现有 `intent/delta/source/done`，新增一种 `image` 事件（含缩略图 URL、vision trace）；
- `GET /v1/vision/image/{image_id}`：缩略图（长边 640），仅本地落盘图；
- 限制：≤5 MB、`jpeg/png/webp`、单用户 20 次/分钟（复用 `rate_limit_rpm`）；
- 前端 `web/src`：输入区加上传按钮 + 缩略图预览（`components/ImageUpload.tsx`），消息流支持 `image` 气泡，回答里的证据图点击可放大。

### 6.8 隐私与安全

- 上传即剥 EXIF（含 GPS），文件名改 `uuid`，落 `data/uploads/`，24h TTL 清理（启动时 + 每小时扫描）；
- 仅把图片发给 `LLM_API_BASE`（可配置 `vision.send_image_to_vlm=false` 关闭）；不写日志原图，只写 hash 与尺寸；
- 人物、证件、非食物：VLM 判 `is_food=false` 直接拒绝，并立即删除文件；
- 置信度低必须显式标注，新增确定性检查 `check_vision_confidence(answer, confidence)`（与现有 `check_*` 同性质，不只靠提示词）。

### 6.9 降级矩阵

| 故障 | 表现 | 处理 |
|---|---|---|
| Neo4j 不可用 | 图通道连接失败 | 切内存后端，trace `graph_backend=memory` |
| 社区向量缺失 | 全局检索无向量 | 用 bge-m3 现算摘要向量并缓存；再失败则 global off |
| CLIP 权重缺失 | 图片无法编码 | 视觉入口提示「视觉检索未启用」，纯文本继续 |
| VLM 超时/不支持视觉 | 无法抽食材 | 退 CLIP-only，回答不声称「我识别了食材」 |
| 图片超限/格式错 | 上传失败 | 明确提示尺寸与格式要求 |

---

## 7. 配置变更

`config/retrieval.yaml` 的 `graph` 段全量重写（这次真的被读取）：

```yaml
retrieval:
  graph:
    enabled: true
    backend: auto              # auto | neo4j | memory
    local_top_k: 50
    global_top_k: 8
    max_hops: 3
    hop_decay: [1.0, 0.7, 0.5]
    local_weight: 0.9
    global_weight: 0.6
    pinned_min: 2
    link_threshold: 0.88
    link_llm: true
    evidence_token_budget: 1200
    summary_token_budget: 800
    stoplist_df_ratio: 0.20
    summary_llm_levels: [L1, L2]                     # 决策 D2：L0 走模板
    summary_cache: data/processed/community_summaries.json
    whitelist: [USES, NEEDS_TOOL, USES_TECHNIQUE, BELONGS_TO, HAS_FLAVOR]
    overview_patterns: [哪些, 有什么, 都有啥, 有啥, 适合, 推荐一桌, 搭配, 随便搭, 一桌菜, 几菜几汤]
```

新增 `config/vision.yaml`：

```yaml
vision:
  enabled: true
  encoder: local               # local | remote
  image_model_path: ./models/chinese-clip-vit-base-patch16
  collection: rag_dish_images_v1
  es_index: recipe_images_v1
  clip_high: 0.86
  clip_mid: 0.70
  margin: 0.04
  vlm_enabled: true
  vlm_timeout_s: 8
  max_upload_mb: 5
  upload_ttl_hours: 24
  max_gallery: 8
```

`settings.py` 新增对应字段（全部走 `BaseSettings`，业务代码不读环境变量）；`.env.example` 同步补 `VISION_ENABLED` 等开关与说明。

---

## 8. 评测体系

### 8.1 数据集

| 文件 | 规模 | 字段 |
|---|---|---|
| `data/eval/golden_graph.jsonl` | 60 条（local 20 / constraint 20 / substitute 10 / global 10） | `query, kind, expect{linked, graph_mode, gold_ids}, answerable` |
| `data/eval/golden_vision.jsonl` | 179 张（留一图）+ 30 张食材标注 + 10 张负样本 | `image_id, split(gallery/query), gold_dish, gold_ingredients, is_food` |

### 8.2 指标与门槛

| 套件 | 指标 | 门槛 |
|---|---|---|
| graph | 实体链接准确率（60 条） | ≥0.85 |
| graph | 约束求解精确率（含/不含 20 条） | = 1.00 |
| graph | 替代答案证据可溯（10 条） | = 100% |
| graph | 全局品类覆盖率（10 条概览） | ≥0.80 |
| graph | 图证据带 chunk_id 比例 | = 100% |
| graph | 局部 / 全局 p95 延迟 | ≤120ms / ≤200ms |
| graph | 消融：同 40 条问句 `recall@5` 提升 | ≥+0.02（否则图权重降到 0.3 并记录原因） |
| vision | 识菜 top1 / top3 | ≥0.55 / ≥0.75 |
| vision | 食材识别 P / R / F1 | ≥0.75 / ≥0.65 / ≥0.70 |
| vision | 错误硬答率（低置信仍给唯一答案） | ≤5% |
| vision | 非食物拒答率 | = 100% |
| vision | CLIP 路径 p95 / VLM 路径 p95 | ≤400ms / ≤1.5s |
| vision | 图→推荐人工可用率（20 条，1–5 分） | ≥0.80（≥4 分占比） |

### 8.3 消融设计

- **graph**：`channels minus graph` vs `含 graph`，同批 40 条，比较 `recall@5 / nDCG@10 / 平均耗时`；
- **vision**：`caption 桥接（图→caption→文本检索）` vs `纯图-图 CLIP` vs `双路融合`，比较 top3 与食材 F1；
- 结果写进 `reports/eval_latest.md` 新章节，同时归档到 `reports/eval/runs/`。

### 8.4 接入 `run_eval.py`

- 新增 `--only graph,vision`；`fast` 套件跑 graph（不跑 LLM 链接）、`standard` 加 vision（CLIP-only）、`full` 全量（含 VLM 与消融）；
- `report.py` 增加 graph / vision 两个 block 与综合分权重；基线仍按套件分开存，避免不可比；
- 修 `suites.run_retrieval` 的 `plan_channels(query=…)` 传参错误（当前会崩）。

---

## 9. 实施计划

### M0 地基与迁移（约 1 天）

| 任务 | 改动文件 | 验收 |
|---|---|---|
| schema 常量 + v2 抽取 | `graph/schema.py`、`graph/extract.py` | `python -m cookrag.graph.extract` 产出 5k± 边，`dropped` 有记录 |
| 实体归一 + 合并日志 | `graph/normalize.py` | 抽样 20 个 norm 正确，`merges.jsonl` 可回滚 |
| 图写入重构 + 重建 | `ingest/graph.py`、`scripts/build_graph.py` | `--rebuild` 后 Neo4j 计数与 triples 一致；`MATCH ()-[r]->() RETURN type(r)` 全为英文白名单类型（D1） |
| 校验扩展 | `graph/verify.py` | `--provenance` 通过；tips 未入图 |

### M1 局部 GraphRAG（约 1.5 天）

| 任务 | 改动文件 | 验收 |
|---|---|---|
| 实体链接三级 | `retrieval/graph_link.py` | 单测覆盖 alias/vector/llm/none 四态 |
| 局部检索模板 | `retrieval/graph_local.py`、`retrieval/graph_store.py` | 约束求解在 5 条样例上 100% 正确 |
| 管道接线 + trace | `retrieval/pipeline.py`、`orchestrator.py` | 链路页出现 `graph_link/graph_local/graph_budget` |
| 图证据进 prompt | `orchestrator/answer.py` | 回答含图证据且无新增数字（用量检查通过） |
| 替代工具改造 | `tools/substitute.py` | 「没有蚝油用什么代替」返回带证据的替代 |

### M2 视觉索引（约 1 天，可与 M0/M1 并行）

| 任务 | 改动文件 | 验收 |
|---|---|---|
| 抽图与元数据 | `scripts/build_vision_index.py`、`data/processed/images.jsonl` | 353 张入库、179 道覆盖、去重报告 |
| CLIP 编码与集合 | `vision/encoder.py`、`vision/indexer.py` | 建库自检：同 dish 同图 top1 ≥0.95 |
| caption（可选） | `vision/caption.py`、`scripts/build_vision_index.py --captions` | 抽 10 张人工看：描述无幻觉 |
| ES 图片索引 | `vision/indexer.py` | 「红色的汤」能搜到图 |

### M3 视觉理解与接入（约 1.5 天）

| 任务 | 改动文件 | 验收 |
|---|---|---|
| 三档决策 + VLM | `vision/understand.py` | 高/中/低/越界四态各有 trace |
| 工具与 API | `tools/vision.py`、`api/routes_vision.py` | `curl -F file=@x.jpg` 返回 SSE |
| 编排接入（图→实体→图约束） | `orchestrator.py`、`agentic/router.py` | U1/U2/U3 三条用例走通 |
| 前端上传与证据图 | `web/src/components/ImageUpload.tsx`、`web/src` | 上传→回答→点图可看原图 |
| 隐私与检查 | `vision/storage.py`、`agentic/checks.py` | EXIF 已剥、24h 清理、低置信有提示 |

### M4 全局 GraphRAG + 评测（约 1.5 天）

| 任务 | 改动文件 | 验收 |
|---|---|---|
| IDF 社区 + 摘要 | `graph/community.py`、`graph/summarize.py` | 社区 8–20、最大占比 <60%、违规摘要 0；L1/L2 为 LLM 摘要（含缓存命中记录）、L0 为模板（决策 D2） |
| Community 入库 + 向量 | `graph/loader.py`、`scripts/build_graph.py` | `MATCH (m:Community)` 有 L0/L1/L2 |
| 全局/混合检索 | `retrieval/graph_global.py`、`agentic/router.py` | 「哪些菜适合带饭」走 global，回答带概览 |
| golden 数据集与套件 | `data/eval/golden_graph.jsonl`、`golden_vision.jsonl`、`eval/suites.py` | `run_eval --only graph,vision` 全绿 |
| 阈值校准 + 消融 | `reports/`、`config/` | 阈值有数据支撑，消融结论落盘 |

### M5 文档与演示（约 0.5 天）

- 更新 `使用说明.md`（第 8 章原理、第 9 章新增图与视觉）、`README.md`、`reports/指标口径.md`；
- 出 3 条演示脚本（图识菜 / 图食材推荐 / 集合约束）与 6 张链路截图；
- 更新 `docs/records/implementation_record.md` 的 T15–T21 记录与验收数字。

**总工期约 7 天（可与 M2 并行压缩到 6 天）。** 若只有 4–5 天：只做 M0/M1/M2 + M3 的 CLIP 路径，把社区全局与 VLM 标注为「下一版」。

---

## 10. 风险与取舍

| # | 风险 | 影响 | 对策 |
|---|---|---|---|
| 1 | 关系类型改英文需重建图库（已确认执行，D1） | 迁移一次 | 不引入 APOC；`--rebuild` 全量重建，图是派生数据可随时从语料恢复；重建后跑 4.8 全量校验 |
| 2 | 替代关系稀疏（约 30–60 条） | 「没蚝油怎么办」覆盖有限 | 只答有证据的；其余明说「语料没有」，不引入 curated 表（可配置开启） |
| 3 | 社区仍可能偏稠密 | 全局检索区分度低 | IDF + 停用词 + 最大占比门槛；不达标就只保留 L2 概览不做下钻 |
| 4 | 视觉是闭集 179 类 | 开放世界识别弱 | 明确「库内识别 + 拒答/澄清」，VLM 负责库外兜底描述 |
| 5 | 无 GPU，CLIP CPU 延迟 | 单图 80–150ms | 批量编码 + 结果缓存；VLM 只在中低置信时调用 |
| 6 | VLM 成本/隐私 | 每图一次调用 | 仅中低置信调用；可开关是否外发图片；24h 清理 |
| 7 | 双后端语义漂移 | 内存与 Neo4j 结果不一致 | 同一套模板与打分函数；单测用固定 fixture 双跑对比 |
| 8 | 建图口径再次分裂 | 计数对不上 | 只保留 `graph/extract.py` 一条路径，`ingest` 不再自带抽取 |
| 9 | `Hit` 契约不能改 | 新信息无处放 | 新字段全部加在 `RetrievalResult` / `trace` / `Evidence` |
| 10 | ES mapping 变更风险 | 重灌 2962 块 | 图片走独立索引 `recipe_images_v1` |
| 11 | 评测样本自造、可能过拟合 | 指标虚高 | golden 集由脚本生成 + 人工抽检 20%；消融只看相对提升 |
| 12 | LLM 摘要的缓存失效（D2） | 社区成员变化后仍用旧摘要 | 缓存键取 `community_id`（成员哈希），成员一变 ID 就变、缓存自然失效；`prompt_version` 变更一并失效 |
| 13 | LLM 摘要写出成员外的菜或用量（D2） | 摘要失真、污染全局检索 | 四条硬校验拦截，重写 1 次后降级模板并标 `summary_degraded`；`verify --summaries` 计数为 0 才算通过 |

---

## 11. 附录

### A. 新增/修改文件总表

| 类型 | 文件 |
|---|---|
| 新增 | `graph/schema.py`、`graph/normalize.py`、`graph/loader.py`、`scripts/build_graph.py` |
| 新增 | `retrieval/graph_link.py`、`retrieval/graph_local.py`、`retrieval/graph_global.py`、`retrieval/graph_store.py` |
| 新增 | `vision/__init__.py`、`vision/encoder.py`、`vision/indexer.py`、`vision/understand.py`、`vision/caption.py`、`vision/storage.py`、`tools/vision.py`、`api/routes_vision.py`、`scripts/build_vision_index.py` |
| 新增 | `data/eval/golden_graph.jsonl`、`data/eval/golden_vision.jsonl`、`eval/vision.py`、`config/vision.yaml` |
| 新增 | `web/src/components/ImageUpload.tsx` |
| 修改 | `graph/extract.py`、`graph/community.py`、`graph/summarize.py`、`graph/verify.py` |
| 修改 | `ingest/graph.py`、`ingest/indexer.py`、`scripts/build_index.py` |
| 修改 | `retrieval/channels.py`、`retrieval/pipeline.py`、`agentic/router.py`、`orchestrator/orchestrator.py`、`orchestrator/answer.py`、`agentic/checks.py` |
| 修改 | `tools/substitute.py`、`api/app.py`、`web/src/{App.tsx,api.ts,types.ts}` |
| 修改 | `settings.py`、`config/retrieval.yaml`、`pyproject.toml`、`.env.example` |
| 修改 | `eval/suites.py`、`scripts/run_eval.py`、`reports/{指标口径.md,eval_latest.md}`、`使用说明.md`、`README.md`、`docs/records/implementation_record.md` |

### B. 数据结构增量

```python
# 复用现有 models.Evidence（当前无人使用）
Evidence(evidence_id="E3", kind="triple", text="五花肉 用了 土豆",
         source=SourceRef(dish_id="meat_dish/土豆炖五花肉", chunk_id="a1b2c3"),
         score=0.87, channel="graph")

# RetrievalResult 增量
graph_mode: str                 # off|local|global|hybrid
graph_evidence: list[Evidence]
graph_stats: dict               # {"link_ms":3,"local_ms":41,"triples":37,"communities":2}
pinned: list[str]               # 满足硬约束的 dish_id
```

### C. 验收命令速查

```bash
# 建图与校验
python scripts/build_graph.py --rebuild
python -m cookrag.graph.verify --provenance
python -m cookrag.graph.verify --summaries

# 视觉索引
python scripts/build_vision_index.py --captions
python scripts/build_vision_index.py --self-check

# 评测
python scripts/run_eval.py --suite fast --only graph
python scripts/run_eval.py --suite standard --only graph,vision
python scripts/run_eval.py --suite full --tag "graphrag+vision v1" --fail-on-regression

# 降级演练
docker compose stop neo4j && curl -s localhost:8000/v1/chat ... # 应返回结果且 trace 标 memory
```

### D. 简历叙事建议（数字待 M4 实测后填写，不要先编）

1. **图谱深化**：把「食材倒排」升级为带证据的异构图（7 类业务关系、约 5k 边），实现实体链接三级兜底 + 2 跳局部约束检索 + 社区摘要全局检索；图证据进 prompt 与重排，并接入消融评测——同批 40 条问句 `recall@5` 由 `__` 提升至 `__`，约束类问句精确率 `__`。
2. **多模态入口**：设计「图像 → 实体 → 图约束 → 菜谱」链路，Chinese-CLIP 图-图检索 + VLM 结构化抽取双路，置信度三档与拒答策略；库内 179 类闭集 top3 `__`，食材识别 F1 `__`，错误硬答率 `<__%`。
3. **评测工程**：搭 graph/vision 两套 golden 集与消融门禁（基线回退 >2 分阻断合并），把「图谱有没有用」「多模态值不值」变成可复现数字，而不是主观判断。

**面试要准备的三问**：为什么不用视觉大模型端到端直接答（答：成本/延迟/不可解释/闭集精确命中与图约束）；闭集 179 类怎么谈泛化（答：明确边界 + VLM 负责库外 + 拒答策略）；图到底带来什么（答：集合运算与多跳是向量/关键词做不了的，且消融数据支撑）。

---

## 12. 变更记录

| 版本 | 日期 | 变更 | 决策 |
|---|---|---|---|
| v1 | 2026-12-15 | 初稿：GraphRAG 深化 + 多模态图文检索完整设计 | 待定项 D1/D2 |
| v1.1 | 2026-12-15 | 新增第 0 章评审结论；确认关系类型改英文并重建图库；确认社区摘要 L1/L2 用 LLM、L0 用模板；同步 4.1 / 4.5 / 4.6 / 4.7 / 4.8 / 7 / 9 / 10 与产物、校验、风险表 | D1、D2 已确认 |

**下一动作**：等用户下达「开始」，按 M0 → M1 开工；在此之前不写业务代码、不重建图库、不生成摘要。