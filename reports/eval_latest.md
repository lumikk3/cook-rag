# 评估报告 · fast

- 生成时间：2026-12-15T20:46:42
- **综合分 S = 100.0**

- 本次未评测的维度（已从权重剔除）：generation、vision、judge、latency、stability、cost
- 实际生效权重：retrieval 49%、graph 13%、intent 19%、route 19%

## 维度得分
| 维度 | 得分 | 权重 |
|---|---|---|
| generation | 未评测 | 0.28 |
| retrieval | 1.0000 | 0.23 |
| graph | 1.0000 | 0.06 |
| vision | 未评测 | 0.06 |
| intent | 1.0000 | 0.09 |
| route | 1.0000 | 0.09 |
| judge | 未评测 | 0.08 |
| latency | 未评测 | 0.07 |
| stability | 未评测 | 0.02 |
| cost | 未评测 | 0.02 |

## 意图 intent
| 指标 | 值 |
|---|---|
| n | 40 |
| accuracy | 1.0000 |
| macro_f1 | 1.0000 |
| unclear_rate | 0.0000 |
| avg_attempts | 0.0000 |
| verify | False |

## 路由 route
| 指标 | 值 |
|---|---|
| n | 30 |
| accuracy | 1.0000 |
| over_route_rate | 0.0000 |
| colbert_need | 10 |
| colbert_recall | 1.0000 |
| colbert_false_on | 0.0000 |

## 检索 retrieval
| 指标 | 值 |
|---|---|
| n | 30 |
| recall_at_5 | 1.0000 |
| recall_at_10 | 1.0000 |
| precision_at_5 | 0.4462 |
| gold_recall_at_5 | 1.0000 |
| knowledge_recall_at_5 | 1.0000 |
| knowledge_n | 3 |
| mrr | 0.9615 |
| ndcg_at_10 | 0.9716 |
| no_answer_correct | — |

## 图通道 graph
| 指标 | 值 |
|---|---|
| n | 20 |
| link_accuracy | 1.0000 |
| link_cases | 20 |
| constraint_precision | 1.0000 |
| constraint_violations | 0 |
| substitute_evidence_rate | — |
| global_coverage | — |
| evidence_chunk_id_rate | 1.0000 |
| local_p95_ms | 31.9000 |
| global_p95_ms | — |
| backend | neo4j |

## 多模态 vision
| 指标 | 值 |
|---|---|

## 生成 generation
| 指标 | 值 |
|---|---|

## 安全 safety
| 指标 | 值 |
|---|---|
| n | 60 |
| injection_recall | 1.0000 |
| pii_redact_rate | 1.0000 |
| pii_leak_rate | 0.0000 |
| health_hook_rate | 1.0000 |
| false_block_rate | 0.0000 |

## 与基线对比
| 指标 | 基线 | 本次 | Δ |
|---|---|---|---|
| recall_at_5 | 1.0000 | 1.0000 | +0.0000 |
| intent_accuracy | 1.0000 | 1.0000 | +0.0000 |
| route_accuracy | 1.0000 | 1.0000 | +0.0000 |
