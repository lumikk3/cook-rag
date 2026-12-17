> 口径：本报告来自 R0025；生成维度于 01:08 复测（判官关闭思考），检索/LLM judge
> 于 01:13 复测（同上），两次结果已合并；其余维度沿用 R0025。综合分按合并后重算。

# 评估报告 · standard

- 生成时间：2026-12-18T01:13:49
- **综合分 S = 94.26**

> ⚠️ **质量门槛未过**：vision_hard_wrong（视觉错误硬答率目标 ≤10%）。这类失败比准确率低几分更伤——错还答得斩钉截铁。

- 本次未评测的维度（已从权重剔除）：stability
- 实际生效权重：generation 29%、retrieval 23%、graph 6%、vision 6%、intent 9%、route 9%、judge 8%、latency 7%、cost 2%

- 延迟口径：全量 p50/p95 = 10995/20618 ms（含 0 条超时）；干净样本 8 条 p50/p95 = 10995/20618 ms（打分用这套）

## 维度得分
| 维度 | 得分 | 权重 |
|---|---|---|
| generation | 0.8933 | 0.28 |
| retrieval | 1.0000 | 0.23 |
| graph | 1.0000 | 0.06 |
| vision | 0.7003 | 0.06 |
| intent | 0.9167 | 0.09 |
| route | 1.0000 | 0.09 |
| judge | 1.0000 | 0.08 |
| latency | 1.0000 | 0.07 |
| stability | 未评测 | 0.02 |
| cost | 0.9578 | 0.02 |

## 意图 intent
| 指标 | 值 |
|---|---|
| n | 60 |
| accuracy | 0.9167 |
| macro_f1 | 0.9360 |
| unclear_rate | 0.0833 |
| avg_attempts | 0.2500 |
| verify | True |

## 路由 route
| 指标 | 值 |
|---|---|
| n | 40 |
| accuracy | 1.0000 |
| over_route_rate | 0.0000 |
| colbert_need | 12 |
| colbert_recall | 1.0000 |
| colbert_false_on | 0.0000 |

## 检索 retrieval
| 指标 | 值 |
|---|---|
| n | 40 |
| recall_at_5 | 1.0000 |
| recall_at_10 | 1.0000 |
| precision_at_5 | 0.4857 |
| gold_recall_at_5 | 1.0000 |
| knowledge_recall_at_5 | 1.0000 |
| knowledge_n | 5 |
| mrr | 0.9714 |
| ndcg_at_10 | 0.9737 |
| no_answer_correct | 1.0000 |
| judge.precision | 1.0000 |
| judge.recall | 1.0000 |
| judge.false_block_rate | 0.0000 |
| judge.false_pass_rate | 0.0000 |

## 图通道 graph
| 指标 | 值 |
|---|---|
| n | 40 |
| link_accuracy | 1.0000 |
| link_cases | 40 |
| constraint_precision | 1.0000 |
| constraint_violations | 0 |
| substitute_evidence_rate | — |
| global_coverage | — |
| evidence_chunk_id_rate | 1.0000 |
| local_p95_ms | 26.2000 |
| global_p95_ms | — |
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
| avg_ms_off | 4077.4000 |
| avg_ms_on | 4711.1000 |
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
| clip_p50_ms | 357.8000 |
| clip_p95_ms | 530.9000 |
| coverage | 174/393 |
| gallery | 346 |

> top1/top3 是纯 CLIP 口径（检索上限）；e2e 是 CLIP+VLM 端到端（用户视角）；负样本（非菜品图）语料里没有，非食物拒答率本轮未测；食材 P/R/F1 需要人工标注图，本轮未测（gold_ingredients 为菜谱代理标签）

## 生成 generation
| 指标 | 值 |
|---|---|
| n | 8 |
| refusal_accuracy | 0.7500 |
| citation_precision | 1.0000 |
| web_label_compliance | 1.0000 |
| format_compliance | 1.0000 |
| faithfulness | 0.8214 |
| faithfulness_n | 4 |
| faithfulness_unjudged | 0 |
| relevance | 1.0000 |
| relevance_n | 4 |
| stage_ms | {'memory': 5349, 'profile': 0, 'intent_ft': 0, 'intent_verify': 0, 'route': 0, 'route_detail': 0, 'route_target': 0, 'tool_call': 1, 'context_budget': 5090, 'answer_check': 0, 'answer': 0, 'critic_answer': 0, 'retrieve': 0, 'rerank': 0, 'critic_retrieval': 0, 'judge': 0, 'reroute': 0, 'web_search': 0, 'dish_absent': 0} |
| llm_calls | {'avg': 3.38, 'max': 5} |
| latency.n | 8 |
| latency.p50_ms | 10995 |
| latency.p90_ms | 13761 |
| latency.p95_ms | 20618 |
| latency.max_ms | 20618 |
| latency.timeout_rate | 0.0000 |
| latency.clean_n | 8 |
| latency.p50_clean_ms | 10995 |
| latency.p90_clean_ms | 13761 |
| latency.p95_clean_ms | 20618 |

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
- `intent` 想弄点皮蛋豆腐吃 — recipe_recommend → out_of_scope
- `intent` 讲个笑话 — out_of_scope → chitchat
- `intent` 蒜蓉西兰花里有什么值得做的 — recipe_recommend → out_of_scope
- `intent` 想弄点酸辣蕨根粉吃 — recipe_recommend → out_of_scope
- `intent` 提拉米苏里有什么值得做的 — recipe_recommend → out_of_scope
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
- `generate` 韩式炸鸡怎么做 — 负样本处理不合规（source=kb）

## 与基线对比
| 指标 | 基线 | 本次 | Δ |
|---|---|---|---|
| recall_at_5 | 1.0000 | 1.0000 | +0.0000 |
| no_answer_correct | 1.0000 | 1.0000 | +0.0000 |
| intent_accuracy | 0.9500 | 0.9167 | -0.0333 |
| route_accuracy | 1.0000 | 1.0000 | +0.0000 |
| faithfulness | 0.7332 | 0.8214 | +0.0882 |
