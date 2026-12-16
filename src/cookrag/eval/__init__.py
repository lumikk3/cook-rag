"""评估套件（规格 15 / T12）。

现行入口只有两个，其余模块请勿调用：

- `suites.py`：各维度评测实现（意图/路由/检索/judge/生成/安全/延迟）
- `report.py` + `metrics.py`：指标归一、加权综合分、报告落盘

历史遗留的 `intent.py / routing.py / security.py / mealplan.py /
graph.py / rewrite.py / reflex.py / retrieval.py` 是旧版独立脚本，
已被 `suites.py` 取代，保留仅为对照旧口径，不再参与任何报告计算；
它们的数据入口已从 `data/eval/legacy/` 改回现行 `golden_*.jsonl`
（死链修复），`security.py` 另按 `golden_safety.jsonl` 重写了判据。
"""
