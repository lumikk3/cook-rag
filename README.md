# 尝尝咸淡 · Agentic RAG 菜谱问答

[![ci](https://github.com/lumikk3/cook-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/lumikk3/cook-rag/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

基于 [Anduin2017/HowToCook](https://github.com/Anduin2017/HowToCook)（Unlicense）393 条语料
（374 道菜 + 19 条 tips）的 **Agentic RAG** 问答系统：四路混合检索保证答案来自原文，模型可以
按问题复杂度自己选工具，每个决策都有预算护栏，效果用可复现的评测说话。

![界面](docs/assets/app_sidebar.png)

| 回答与引用 | 完整菜谱原文 |
|---|---|
| ![回答](docs/assets/answer.jpg) | ![原文](docs/assets/lib_doc.png) |

## 它是什么

- **不是「把菜谱塞进向量库再拼 prompt」**：向量 + BM25 + Neo4j 图 + ColBERT 四路召回，
  RRF 融合后 bge-reranker 重排，再由 judge 判断「这批证据够不够」；不够就换通道 / 放宽 /
  改写 / 分解，超预算才联网或明确说查不到。
- **两种执行模式**：`workflow` 是规则编排（默认，稳定）；`agent` 让模型用 function calling
  自选工具，服务端强制步数、工具次数和超时。两者在同一批真人问法上做过 A/B。
- **评测先行**：9 个维度 + 安全硬门槛 + 回归基线 + bootstrap 95% CI；另有 60 条人工问法、
  10 条多步任务、200 情景 × 6 轮的多轮情景集。
- **负结果照实写**：图通道局部消融没有正向增量，权重降到 6%，只保留证据溯源与概览检索；
  拍照找菜 top1 0.41，不包装成「已解决」。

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

每一步都能在页面上回放：意图判定 → 通道选择 → 召回 → 重排 → judge → 工具调用 → 预算消耗。

![链路](docs/assets/trace.jpg)

## 结果

`standard` 套件与人工问法集的实测值，取自最新一轮归档（[reports/summary.md](reports/summary.md)）。
**各维度 n 不同，n<30 的指标只用于回归对比，不作效果承诺。**

| 维度 | 指标 | 结果 | 样本 |
|---|---|---|---|
| 检索 | Recall@5 / MRR | 1.0000 / 0.9857 | n=40 |
| 意图 | accuracy | 0.9167 | n=60 |
| 路由 | accuracy | 1.0000 | n=40 |
| 生成 | 引用精确率 / 格式合规 | 1.0000 / 0.8750 | n=8 |
| 生成 | faithfulness（LLM 判官） | 0.8772 | n=4（可答样本） |
| 生成 | 端到端延迟 p50 / p95 | 17.1s / 22.0s | n=8 |
| 图通道 | 消融增量（开 vs 关） | 0.0000（无正向增量） | n=40 |
| 真实问法 | Recall@5 / MRR | 0.9811 / 0.8132 | n=53（95% CI 0.9434–1.0000） |
| 真实问法 | 引用精确率 / 忠实性 | 0.5000 / 0.7989 | n=14 / 12 |
| Agent A/B | workflow / agent 成功率 | 0.938 / 0.875 | n=16（单轮问法） |
| 多步任务 | workflow / agent 成功率 | 0.700 / 0.800 | n=10 |
| 多轮情景 | 20 情景 × 6 轮通过率 | 0.9083 | n=120；其中边界通过 37 轮 |
| 多模态 | 纯 CLIP top1 / VLM 端到端 top1 | 0.4138 / 0.6500 | n=58 / 20 |
| 安全 | 注入召回 / PII 泄漏 | 1.0000 / 0.0000 | n=60 |

延迟瓶颈在上游 LLM（单词 8–17s），服务端已把模型加载移到启动预热并给出分阶段耗时；
这一栏不要和「本地检索 20ms」比较，口径不同。完整数据、失败样本与置信区间见
[reports/](reports/)，指标定义见 [指标口径](reports/指标口径.md)。

## 快速开始

```bash
pip install -e ".[dev]"
cp .env.example .env
docker compose up -d --wait
python scripts/fetch_corpus.py
python scripts/build_index.py
python -m uvicorn cookrag.main:app --port 8000
```

打开 `http://127.0.0.1:8000/app/`。没填真实模型 Key 时自动进入降级模式，问答仍可用。
逐屏说明、常见报错见 [使用说明](使用说明.md)。

常用命令：

| 命令 | 作用 |
|---|---|
| `make test` / `cd web && npm test` | 后端单测 / 前端测试 |
| `make eval-fast` | 意图 / 路由 / 检索 / 安全快集 |
| `python scripts/run_eval.py --suite standard --stable-fast` | 加 judge + 生成 |
| `python scripts/run_real_eval.py` | 人工问法集 + 置信区间 |
| `python scripts/ab_agent.py` / `python scripts/run_agent_tasks.py` | workflow vs agent A/B / 多步任务 |
| `python scripts/run_scenario_eval.py --limit 5 --max-turns 6 --judge` | 多轮情景评测 |
| `make recall-probe` | 类别级召回门禁（不调 LLM） |
| `make lint` | ruff + mypy |

## 目录

```
src/cookrag/   后端：agentic / retrieval / graph / vision / eval / security / tools / api
web/           React 19 + Vite 前端
scripts/       数据管道、评测、A/B、MCP 冒烟
data/eval/     评测集（golden_*、人工问法、多步任务、多轮情景）
reports/       评测报告与指标口径
docs/          设计文档、技术文章、截图
deploy/        Caddy + compose 公网部署
```

## 文档

- [技术文章](docs/blog/)：评测先行、GraphRAG 负结果、Agent 工具循环、多轮情景评测
- [设计文档](docs/design/)：Agentic RAG 与评估体系、GraphRAG 与多模态、多租户与审计
- [结果汇总](reports/summary.md) / [真实问法集](reports/real_eval.md) / [A/B 报告](reports/ab_agent.md)
- [使用说明](使用说明.md) / [部署](deploy/README.md)

## 已知边界

- 人工问法集由作者撰写，不是线上日志；生成维度样本小（n=8，可答 4），看数字先看 n。
- 延迟 p50 在 11–17s，瓶颈是上游 LLM；还没做首 token 流式与简单问题快模型路由。
- 多模态适合「找候选」不适合「认准」；图通道局部召回无增量，后续仍无改善会下线 local。
- 多轮情景全量 109/120，其中 37 轮是语料里确实没有的边界题，分开报，不并成一个准确率。

## License

代码 MIT；`data/` 中来自 HowToCook 的菜谱内容遵循其 Unlicense。