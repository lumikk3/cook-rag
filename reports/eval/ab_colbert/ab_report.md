# ColBERT A/B（检索维度，2026-12-15）

样本：42 条 = 全部 12 条 `complex` + 固定随机 30 条普通样本（随机种子 20261215，两次跑同一批）。

## 结果

| 指标 | 关闭 | 开启 | Δ |
|---|---|---|---|
| recall_at_5 | 1.0000 | 1.0000 | +0.0000 |
| recall_at_10 | 1.0000 | 1.0000 | +0.0000 |
| mrr | 1.0000 | 1.0000 | +0.0000 |
| complex_recall_at_5 | 1.0000 | 1.0000 | +0.0000 |
| complex_recall_at_10 | 1.0000 | 1.0000 | +0.0000 |
| complex_mrr | 1.0000 | 1.0000 | +0.0000 |
| p95 单问耗时（含重排/首轮模型预热） | 6987 ms | 6876 ms | -111 ms |

结论：**样本饱和，A/B 判定不了增益**——关掉词级晚交互，这 12 条复杂问句也全部 R@5=1.0、MRR=1.0，
天花板效应把差值压成 0；延迟差 -111ms 属于预热噪声（该 p95 含重排器首次加载，不是纯检索耗时）。

## 为什么修完 bug 才有这次数据

第一轮 A/B 两组数字完全一样，原因是 `Hit.channel` 的 Literal 只允许
`vector/keyword/graph/community`，colbert 产出的 hit 在构造时 pydantic 校验失败，
被 `except` 吞掉并打了 `colbert_channel_failed` 警告——**通道其实一次都没生效**。
补上 `colbert` 枚举后，`#/trace` 里能看到 `channel_counts.colbert` 有值（实测一次复杂问句入融合 13 条）。

## 索引质量单独抽查（这才是能说明问题的部分）

在 2962 条 chunk 里随机抽 800 条做池，看 gold 菜的排名与分数分布：

| 问句 | 池内 gold 排名 | 分数 mean / std | Top1 |
|---|---|---|---|
| 黄焖鸡怎么做才不腥，焯水那一步和直接下锅比有什么区别 | 1 | — / — | meat_dish/黄焖鸡 |
| 糖醋排骨怎么调汁才挂得住，先炸还是先炖哪个顺序更对 | 1 | 15.50 / 0.70 | meat_dish/糖醋排骨 |
| 清蒸鲈鱼到底蒸几分钟，大火和小火分别要多久 | 1 | 13.08 / 0.53 | aquatic/清蒸鲈鱼 |

分数有区分度（标准差 0.5–0.7，跨度 5 分左右），gold 在 800 条池子里稳定排第 1，
说明「bge-m3 token 隐状态 + 128 维固定投影 + MaxSim」这套自建晚交互是有效的，不是随机排序。

## 成本实测（CPU，14 线程，torch 2.15.0+cpu）

| 环节 | 耗时 | 说明 |
|---|---|---|
| 全量建索引 | 1791 s（约 30 min） | 2962 chunk / 210183 token，产物 50MB fp16 |
| 单次 query 编码 | 400–800 ms | 21–22 token；线程数 1 时约 530ms，默认 14 线程约 830ms，机器空闲时更低 |
| 300 条候选 MaxSim | 50–200 ms | 向量化（一次 matmul + reduceat）后；逐 chunk 循环版本是 0.7–3 s，已废弃 |
| LLM token | 0 | 完全本地 |

## 结论与默认开关

- 分数与排名质量可信，成本集中在「单次 query 编码」这 0.4–0.8 秒；
- 只对复杂问题（复杂分 ≥2）启用，短问句完全不付这份成本；配餐类不加；
- 因为评估集在当前语料上已经饱和、A/B 测不出召回增益，**保留默认开启（仅复杂问句）**，
  理由：复杂问句本来就慢（10s 级），0.4s 占比可忽略，而它对难问句的排序质量已单独验证；
- 需要关掉时不用改代码：环境变量 `COLBERT_ENABLED=0`（整条通道摘除），
  或把 `config/retrieval.yaml` 里 `colbert.enabled` 改成 `false`。

## 复现

```bash
python scripts/build_colbert_index.py			# 建索引（增量）
python scripts/check_colbert.py				# 索引可用性 + 编码/打分耗时
python scripts/_probe_colbert_quality.py		# 800 池抽查 gold 排名
python scripts/ab_colbert.py				# 开/关对比，产物写到 reports/eval/ab_colbert/
```