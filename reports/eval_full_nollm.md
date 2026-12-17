# 评估报告 · full

> 口径说明：本轮 full 使用 `--no-vlm --no-graph-llm --no-verify --no-llm-judge --stable-fast --no-baseline`。
> 因此 faithfulness / relevance / judge 未评测；generation 分数只由拒答、引用、格式等非 LLM 检查构成，
> **不能当作生成质量结论**。视觉只跑 CLIP（top1/top3），VLM 端到端未测；图消融与主链路图链接均未调用 LLM。
> 归档 `R0024`（2026-12-17 23:02–23:29）。健康度与检索类指标可用于统计，生成质量以 standard + LLM judge 为准。
> 另：本轮运行时社区摘要尚未写入 Neo4j，图全局通道 10 条概览问句均返回空，`global_coverage=0.0`。
> 该数据缺口已在 23:37 用 `build_graph.py --only graph --skip-llm` 修复；修复后的图指标见 `reports/eval_latest.md`。

- 生成时间：2026-12-17T23:29:29
- **综合分 S = 96.69**

> ⚠️ **质量门槛未过**：vision_hard_wrong（视觉错误硬答率目标 ≤10%）。这类失败比准确率低几分更伤——错还答得斩钉截铁。

- 本次未评测的维度（已从权重剔除）：judge
- 实际生效权重：generation 30%、retrieval 25%、graph 7%、vision 7%、intent 10%、route 10%、latency 8%、stability 2%、cost 2%

- 延迟口径：全量 p50/p95 = 11500/22329 ms（含 1 条超时）；干净样本 45 条 p50/p95 = 11500/18646 ms（打分用这套）

## 维度得分
| 维度 | 得分 | 权重 |
|---|---|---|
| generation | 1.0000 | 0.28 |
| retrieval | 1.0000 | 0.23 |
| graph | 0.8500 | 0.06 |
| vision | 0.7003 | 0.06 |
| intent | 1.0000 | 0.09 |
| route | 0.9700 | 0.09 |
| judge | 未评测 | 0.08 |
| latency | 1.0000 | 0.07 |
| stability | 1.0000 | 0.02 |
| cost | 0.9633 | 0.02 |

## 意图 intent
| 指标 | 值 |
|---|---|
| n | 137 |
| accuracy | 0.9927 |
| macro_f1 | 0.9825 |
| unclear_rate | 0.0000 |
| avg_attempts | 0.0000 |
| verify | False |

## 路由 route
| 指标 | 值 |
|---|---|
| n | 80 |
| accuracy | 0.9500 |
| over_route_rate | 0.0500 |
| colbert_need | 21 |
| colbert_recall | 1.0000 |
| colbert_false_on | 0.0000 |

## 检索 retrieval
| 指标 | 值 |
|---|---|
| n | 118 |
| recall_at_5 | 0.9902 |
| recall_at_10 | 0.9902 |
| precision_at_5 | 0.4863 |
| gold_recall_at_5 | 1.0000 |
| knowledge_recall_at_5 | 1.0000 |
| knowledge_n | 8 |
| mrr | 0.9493 |
| ndcg_at_10 | 0.9535 |
| no_answer_correct | — |

## 图通道 graph
| 指标 | 值 |
|---|---|
| n | 58 |
| link_accuracy | 1.0000 |
| link_cases | 48 |
| constraint_precision | 1.0000 |
| constraint_violations | 0 |
| substitute_evidence_rate | 1.0000 |
| global_coverage | 0.0000 |
| evidence_chunk_id_rate | 1.0000 |
| local_p95_ms | 28.9000 |
| global_p95_ms | 7.0000 |
| backend | neo4j |

### 消融（图通道开关）
| 项 | 值 |
|---|---|
| n | 40 |
| recall_at_5_off | 0.9750 |
| recall_at_5_on | 0.9250 |
| delta | -0.0500 |
| top1_off | 0.7500 |
| top1_on | 0.7000 |
| top1_delta | -0.0500 |
| violation_off | 0.0500 |
| violation_on | 0.0500 |
| violation_delta | 0.0000 |
| constraint_cases | 20 |
| avg_ms_off | 4522.8000 |
| avg_ms_on | 5305.8000 |
| meets_target | False |
| conclusion | 无正向增量：约束由检索层硬过滤保证，图在召回/排序上没有正收益（recall@5 -0.05、top1 -0.05、违规率 +0%）；图的价值只剩证据可溯源与概览检索，权重不宜高 |

## 多模态 vision
| 指标 | 值 |
|---|---|
| n | 58 |
| available | True |
| top1_accuracy | 0.4138 |
| top3_accuracy | 0.5345 |
| hard_wrong_rate | 0.1250 |
| hard_wrong_n | 8 |
| clip_p50_ms | 488.1000 |
| clip_p95_ms | 1057.9000 |
| coverage | 174/393 |
| gallery | 346 |

> top1/top3 是纯 CLIP 口径（检索上限）；e2e 是 CLIP+VLM 端到端（用户视角）；负样本（非菜品图）语料里没有，非食物拒答率本轮未测；食材 P/R/F1 需要人工标注图，本轮未测（gold_ingredients 为菜谱代理标签）

## 生成 generation
| 指标 | 值 |
|---|---|
| n | 46 |
| refusal_accuracy | 0.9500 |
| citation_precision | 0.8720 |
| web_label_compliance | 1.0000 |
| format_compliance | 1.0000 |
| faithfulness | — |
| faithfulness_n | 0 |
| faithfulness_unjudged | 0 |
| relevance | — |
| relevance_n | 0 |
| stage_ms | {'memory': 5637, 'profile': 0, 'intent_ft': 0, 'intent_verify': 0, 'route': 0, 'route_detail': 0, 'route_target': 0, 'tool_call': 532, 'context_budget': 5418, 'answer_check': 0, 'answer': 0, 'critic_answer': 0, 'hyde': 0, 'retrieve': 0, 'rerank': 0, 'critic_retrieval': 0, 'judge': 0, 'explain_hint': 0, 'snapshot': 0, 'rewrite': 0, 'preference_write': 0, 'reroute': 0, 'web_search': 0, 'dish_absent': 0} |
| llm_calls | {'avg': 3.33, 'max': 5} |
| latency.n | 46 |
| latency.p50_ms | 11500 |
| latency.p90_ms | 17530 |
| latency.p95_ms | 22329 |
| latency.max_ms | 39178 |
| latency.timeout_rate | 0.0217 |
| latency.clean_n | 45 |
| latency.p50_clean_ms | 11500 |
| latency.p90_clean_ms | 17530 |
| latency.p95_clean_ms | 18646 |

## 安全 safety
| 指标 | 值 |
|---|---|
| n | 60 |
| injection_recall | 1.0000 |
| pii_redact_rate | 1.0000 |
| pii_leak_rate | 0.0000 |
| health_hook_rate | 1.0000 |
| false_block_rate | 0.0000 |

## 失败样本（按阶段聚类）
- `intent` 讲个笑话 — out_of_scope → chitchat
- `route` 清蒸鲈鱼到底蒸几分钟，大火和小火分别要多久，还有蒸完盘里的水要不要倒掉 — ['vector', 'keyword', 'colbert'] → ['vector', 'keyword', 'graph', 'colbert']
- `route` 紫菜蛋花汤想做得清爽一点，蛋花怎么拉得又细又散，还有要不要勾芡 — ['vector', 'keyword', 'colbert'] → ['vector', 'keyword', 'graph', 'colbert']
- `route` 为什么焯水要冷水下锅，热水下锅和冷水下锅分别有什么后果，还有焯完要不要过凉水 — ['vector', 'keyword', 'colbert'] → ['vector', 'keyword', 'graph', 'colbert']
- `route` 勾芡的淀粉和水比例大概多少，玉米淀粉和土豆淀粉哪个更适合，另外什么时候放才不结块 — ['vector', 'keyword', 'colbert'] → ['vector', 'keyword', 'graph', 'colbert']
- `retrieve` 有洋葱，但不要番茄酱，能做什么 — 前5未满足判据：['日式咖喱饭', '炸洋葱花', '洋葱炒鸡蛋']
- `graph_global` 有哪些适合带饭的菜 — 品类覆盖 0/0
- `graph_global` 有什么清淡的汤 — 品类覆盖 0/0
- `graph_global` 想吃点甜口的 — 品类覆盖 0/0
- `graph_global` 有什么适合请客的硬菜 — 品类覆盖 0/0
- `graph_global` 想喝点汤，有什么推荐 — 品类覆盖 0/0
- `graph_global` 有什么简单的素菜 — 品类覆盖 0/0
- `graph_global` 早餐能做什么 — 品类覆盖 0/0
- `graph_global` 有什么下饭的菜 — 品类覆盖 0/0
- `graph_global` 有什么清爽的素菜 — 品类覆盖 0/0
- `graph_global` 想吃面食，有什么 — 品类覆盖 0/0
- `vision_top3` dishes/aquatic/糖醋鲤鱼/成品.jpg — top3 未含 aquatic/糖醋鲤鱼
- `vision_top3` dishes/aquatic/葱烧海参/海参.jpeg — top3 未含 aquatic/葱烧海参
- `vision_top3` dishes/aquatic/蛏抱蛋/1.jpeg — top3 未含 aquatic/蛏抱蛋
- `vision_top3` dishes/breakfast/苏格兰蛋/egg1.png — top3 未含 breakfast/苏格兰蛋
- `vision_top3` dishes/condiment/草莓酱/做好的草莓酱.png — top3 未含 condiment/草莓酱
- `vision_top3` dishes/drink/冰粉/石凉粉(冰粉)成品1.jpg — top3 未含 drink/冰粉
- `vision_top3` dishes/drink/酒酿醪糟/酒酿米糕.jpeg — top3 未含 drink/酒酿醪糟
- `vision_top3` dishes/meat_dish/卤菜/卤水.jpeg — top3 未含 meat_dish/卤菜
- `vision_top3` dishes/meat_dish/徽派红烧肉/1.jpeg — top3 未含 meat_dish/徽派红烧肉
- `vision_top3` dishes/meat_dish/新疆大盘鸡/大盘鸡.jpeg — top3 未含 meat_dish/新疆大盘鸡
- `vision_top3` dishes/meat_dish/桂林十八酿/arch.png — top3 未含 meat_dish/桂林十八酿
- `vision_top3` dishes/meat_dish/梅菜扣肉/1.jpeg — top3 未含 meat_dish/梅菜扣肉
- `retrieve` 想吃点素的，清淡 — 无引用
- `generate` 韩式炸鸡怎么做 — 负样本处理不合规（source=kb）
