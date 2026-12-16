SHELL := /bin/bash
PY := python
COMPOSE := docker compose

.PHONY: up down fetch index fixtures graph community dev test test-int eval-fast eval-standard eval-full eval-watch eval-baseline bench lint clean post-fix

## 起停 docker-compose，up 等到全部 healthy 才返回
up:
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) down

## 拉取语料并生成 manifest
fetch:
	$(PY) scripts/fetch_corpus.py

## 全量解析、切块、写三库，幂等
index:
	$(PY) scripts/build_index.py

## 从语料生成测试夹具
fixtures:
	$(PY) scripts/make_fixtures.py

## 建图：抽取带溯源的三元组 -> data/processed/triples.jsonl（T15）
graph:
	$(PY) -m cookrag.graph.extract

## 社区发现 + 分层摘要，幂等写回 Neo4j（T16）
community:
	$(PY) -m cookrag.graph.verify --summaries

## 起开发服务，热重载
dev:
	$(PY) -m uvicorn cookrag.main:app --reload --host 0.0.0.0 --port 8000

## 跑单测，不含 integration 标记
test:
	$(PY) -m pytest tests/unit -q

## 跑集成测试，要求依赖已起
test-int:
	$(PY) -m pytest tests/integration -q

## 120 条快集 / 500 条全量
eval-fast:
	$(PY) scripts/run_eval.py --suite fast

eval-standard:
	$(PY) scripts/run_eval.py --suite standard

eval-full:
	$(PY) scripts/run_eval.py --suite full

## 改完代码自动跑（监听 src/ 变动，跑 fast 并做回归门禁）
eval-watch:
	$(PY) scripts/watch_eval.py --suite fast

## 重建基线（确认本次结果可接受后执行）
eval-baseline:
	$(PY) scripts/run_eval.py --suite $(if $(SUITE),$(SUITE),standard) --update-baseline

## Locust 压测，输出报告到 reports/
bench:
	$(PY) -m locust -f tests/bench/locustfile.py --headless --html reports/bench.html

## ruff 加 mypy，CI 与本地同规则
lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m mypy src/cookrag

## 修复后的数据重建与复核（要求 docker compose 已起）：图重建 → 索引孤儿清理 → 一致性/告警复核
post-fix:
	$(PY) scripts/build_graph.py --rebuild
	$(PY) scripts/build_index.py --prune
	$(PY) -m cookrag.ingest.verify --consistency --warnings

clean:
	$(COMPOSE) down -v
