# 尝尝咸淡 · Agentic RAG 菜谱问答

[![ci](https://github.com/lumikk3/cook-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/lumikk3/cook-rag/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

基于 [Anduin2017/HowToCook](https://github.com/Anduin2017/HowToCook)（Unlicense）393 道菜谱的
**Agentic RAG** 问答系统：四路混合检索保证事实来自原文，模型可以自己选工具处理多约束需求，
每个 Agent 决策都有预算护栏和可复现评测。

> 想直接跑起来？看 [小白使用说明](使用说明.md)，或 `docker compose --profile app up -d --build`。
> 想知道为什么这么设计、哪些结论**不成立**？看 [评估口径](reports/指标口径.md)、[技术文章](docs/blog/) 与 [面试讲法](docs/PORTFOLIO.md)。

![界面](docs/assets/app_sidebar.png)

| 回答与引用 | 完整菜谱原文 |
|---|---|
| ![回答](docs/assets/answer.jpg) | ![原文](docs/assets/lib_doc.png) |

链路 Trace：意图秒判 + LLM 复核 → 复杂度评分 → 通道选择 → 双通道召回 → 重排 → judge → 工具调用 → 预算护栏，每一步都能回放：

![链路](docs/assets/trace.jpg)

## 30 秒了解

- **它不是「把菜谱塞进向量库再拼 prompt」**：向量 + BM25 + Neo4j 图 + ColBERT 晚交互四路召回，
  RRF 融合后 bge-reranker 重排，再用 judge 判断「这批证据够不够」；不够就换通道/放宽/改写/分解，
  超预算才联网或坦白查不到。
- **两种执行模式，可 A/B**：`workflow` 是规则编排（稳定、可控）；`agent` 让模型通过
  function calling 自己选 `search_recipes` / `get_recipe_by_id` / `web_search` 等工具，
  服务端强制步数、工具次数、超时预算。
- **评测先行**：9 个维度、安全硬门槛、回归基线、失败样本聚类、bootstrap 95% CI；
  另有 60 条人工撰写的「真实问法」、10 条多步任务，以及 200 情景 × 6 轮的多轮情景集
  （已抽样跑 20 情景 / 120 轮）。
- **负结果照实写**：图通道局部消融没有正向增量（recall/top1 各低 0.05，违规率不变，
  延迟更高），因此权重降到 6%；但修复社区摘要落库后，全局概览问句的品类覆盖达到
  0.9（9/10），这块价值单独保留，不吹成排序提升。拍照找菜 top1 0.41 / 端到端 0.60，
  不吹成「已解决」。
- **工程完整度**：198 条后端单测 + 29 条前端测试、CI、Dockerfile、MCP server、多租户、
  审计、限流、PII/注入防护、结构化日志、SSE 流式。

## 架构

```mermaid
flowchart LR
  U[Web / HTTP / MCP] --> G[输入防护<br/>注入 / PII / 限流]
  G --> I[意图识别<br/>FastText + LLM 复核]
  I --> R[路由<br/>复杂度 / 目标通道]
  R --> W[Workflow 编排]
  R --> A[Agent 工具循环<br/>function calling]
  W --> P[混合检索]
  A --> T[工具池<br/>检索 / 详情 / 替代 / 配餐 / 联网 / SQL]
  T --> P
  P --> V[Milvus 向量]
  P --> K[Elasticsearch BM25]
  P --> C[ColBERT 晚交互]
  P --> N[Neo4j 图]
  V --> F[RRF 融合 + bge-reranker + MMR]
  K --> F
  C --> F
  N --> F
  F --> J[Judge 准入 + 纠正闭环]
  J --> S[答案生成 + 引用 + 后校验]
  S --> O[SSE / 引用抽屉 / Trace 面板]
```

## 结果（照实报告）

以下为 `standard` 套件与人工问法集的实测值。**各维度 n 不同，n<30 的指标只用于回归对比，
不应当作效果承诺**；完整数据、失败样本与置信区间见 `reports/`。

| 维度 | 指标 | 结果 | 样本 |
|---|---|---|---|
| 检索 | Recall@5 | 1.0000 | n=40（full n=118：0.9902） |
| 检索 | MRR | 0.9714 | n=40 |
| 意图 | accuracy | 0.9167 | n=60 |
| 路由 | accuracy | 1.0000 | n=40 |
| 生成 | citation precision / format | 1.0000 / 1.0000 | n=8 |
| 生成 | faithfulness（LLM 判官） | 0.8214 | n=4（可答样本） |
| 生成 | 端到端延迟 p50 / p95 | 11.0s / 20.6s | n=8 |
| 图通道 | 消融增量（开 vs 关） | -0.0500（无正向增量） | n=40 |
| 图全局 | 概览问句品类覆盖 | 0.9000 | n=10（社区摘要落库后） |
| 真实问法 | Recall@5 / MRR | 0.8679 / 0.8796 | n=53（95% CI 0.774–0.943） |
| 真实问法 | 引用精确率 / 忠实性 | 0.4286 / 0.6176 | n=14 / 11 |
| Agent A/B | workflow / agent 成功率 | 0.938 / 0.875 | n=16（单轮问法） |
| 多步任务 | workflow / agent 成功率 | 0.700 / 0.800 | n=10 |
| 多轮情景 | 20 情景 × 6 轮通过率 | 0.9500 | n=120；其中 53 轮为库外边界通过（44.2%） |
| 多轮情景 | 判官答案相关性 / 忠实性 / 上下文相关性 | 0.9067 / 0.9452 / 0.8250 | n=67 / 60 / 60（不含边界轮） |
| 多模态 | 纯 CLIP top1 / VLM e2e top1 | 0.4138 / 0.60 | n=58 / 20 |
| 安全 | 注入召回 / PII 泄漏 | 1.0000 / 0.0000 | n=60 |

> 延迟 p50 主要受上游 LLM 供应商限制（单词约 8–15s）；服务端已把模型加载移到启动预热，
> 并给出分阶段耗时。不要拿这一栏和「本地检索 20ms」比较，口径不同。独立延迟基准
> （n=10）本轮 p50/p95 = 15.6s/33.3s，随上游波动；standard 的 11.0s 是另一轮 n=8。

真实问法集（人工撰写、非模板）与 A/B 结果见
[reports/summary.md](reports/summary.md)、[reports/real_eval.md](reports/real_eval.md)、
[reports/ab_agent.md](reports/ab_agent.md)、[reports/agent_tasks_agent.md](reports/agent_tasks_agent.md)。

## 值得展开讲的三个设计

### 1. Judge 不是「打分」，是「准入 + 纠正」

检索永远能凑出 top-k，问题在于「这批证据够不够回答」。`judge` 输出
`usable / verdict / cause / action`；只有 `accept` 才直接作答，其余触发：

- `reroute`：换检索通道（如 BM25 漏了，换向量/图）；
- `relax_filters`：类目/时间过滤太严，放宽后重查；
- `rewrite`：问句被实体抽取改坏，换回原话或候选改写；
- `decompose`：多约束问题拆成子问题并发检索；
- `clarify`：混合意图先问清楚，不硬答。

每类动作最多 1 次，总计有预算；超预算走联网或明确说「查不到」。这条链路的价值不是
「多调几次模型」，而是**把「不确定」变成可观测的决策**。

### 2. 模型驱动工具循环，和 workflow 做 A/B

`AGENT_TOOL_LOOP=1` 或评测 `mode="agent"` 时，模型拿到 OpenAI-compatible 工具 schema，
自己决定先搜还是先取详情；每次工具结果回填为 observation，再决定下一步。服务端强制：

- `AGENT_MAX_STEPS` / `AGENT_MAX_TOOL_CALLS`：模型不能无限循环；
- 每个工具独立超时；未知工具直接拒绝；
- 工具结果按「不可信数据」包裹，剥离其中的指令注入；
- 预算用尽时给一次「无工具、只基于观察作答」的收尾机会，失败回退 workflow。

同一批真人问法上，workflow 与 agent 的成功率、延迟、工具调用次数见
[reports/ab_agent.md](reports/ab_agent.md)；多步约束任务见
[reports/agent_tasks_agent.md](reports/agent_tasks_agent.md)。**没有证据说 agent 一定更好**，
A/B 的目的就是避免这种想当然。

### 3. 评测先于功能：先定义「怎么算变差」

- 意图训练/测试按菜名哈希切分，query 交集为空，避免自我验证；
- 检索负样本单独算拒答，不混进召回率；
- 生成用 LLM 判官拆事实陈述核对证据，同时保留规则检查（编号、引用、忌口、来源标注）；
- 安全是硬门槛：注入召回 <0.8 或 PII 泄漏 >0，综合分直接 0；
- 每次跑测归档到 `reports/eval/runs/`，与同套件基线比，跌 >2 分记失败；
- 真实问法集给 bootstrap 95% CI，样本量一并写进报告。

## 快速开始

```bash
pip install -e ".[dev]"
cp .env.example .env
docker compose up -d --wait
python scripts/fetch_corpus.py
python scripts/build_index.py
python scripts/build_graph.py --rebuild
python scripts/build_vision_index.py --scan --index
python -m uvicorn cookrag.main:app --port 8000
```

打开 `http://127.0.0.1:8000/app/`。没填真实模型 Key 时自动进入降级模式，问答仍可用。

常用命令：

| 命令 | 作用 |
|---|---|
| `make test` | 198 条后端单测（含查询理解/反思/召回/P0 正确性） |
| `cd web && npm test` | 29 条前端测试 |
| `make eval-fast` | 意图/路由/检索/安全快集 |
| `python scripts/run_eval.py --suite standard --stable-fast` | 加 judge + 生成 |
| `python scripts/run_real_eval.py` | 人工问法集 + 置信区间 |
| `python scripts/ab_agent.py` | workflow vs agent A/B |
| `python scripts/run_agent_tasks.py` | 多步约束任务轨迹 |
| `python scripts/run_scenario_eval.py --limit 5 --max-turns 6 --judge` | 多轮情景评测（完整 20 情景命令见 [报告](reports/scenario_eval_20x6.md)） |
| `make recall-probe` | 类别级召回门禁（65 条食材/约束问法，确定性，不调 LLM） |
| `python scripts/mcp_client_smoke.py` | MCP stdio 客户端冒烟 |
| `make lint` | ruff + mypy |

## 目录

```
src/cookrag/
  agentic/      意图路由后的 judge / critic / 改写 / 分解 / 工具循环
  retrieval/    四路召回、融合、重排、图检索
  graph/        三元组抽取、归一、社区摘要
  vision/       CLIP 编码、索引、VLM 理解
  orchestrator/ workflow 编排、答案生成、SSE 事件
  eval/         9 维评测、真实问法、报告归档
  security/     注入/PII/租户/不可信数据边界
  tools/        检索、详情、替代、配餐、联网、SQL
  api/          FastAPI 路由（chat / library / auth / vision / audit）
web/            React 19 + Vite 前端
scripts/        数据管道、评测、A/B、MCP 冒烟
data/eval/      评测集（人工问法、多步任务、多轮情景）
reports/        评测报告、口径、实施记录
deploy/         公网部署（Caddy + compose）
```

## 限制与下一步

- **真实用户数据不足**：人工问法集不是线上日志；下一步接匿名化真实会话，做在线指标。
- **生成样本偏小**：`standard` 的生成维度只有 8 条，结论以 `full` 归档为准。
- **延迟受上游限制**：p50 11–16s 主要是模型供应商；服务端已预热，下一步做首 token 流式与
  简单问题快模型路由，目标是 p50 <5s（需要换更快的模型或本地推理）。
- **图通道增量为零**：保留它是因为证据可溯源与概览检索，不是因为召回更好；如果后续
  评测仍无增量，会考虑下线，降低运维成本。
- **多模态仍弱**：纯 CLIP top1 0.41，适合「找候选」不适合「认准」；下一步补负样本拒答
  与食材标注，不把它包装成已解决。

## License

代码 MIT；`data/` 中来自 HowToCook 的菜谱内容遵循其 Unlicense。