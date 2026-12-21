"""T13 压测脚本：四场景 40/30/20/10 加权，请求体从评估集采样。

make bench RPS=30 DURATION=5m → locust --headless。期望错误率 ≤0.5%，首字 P95 ≤1.2s。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

try:
    from locust import HttpUser, between, task
except ImportError:  # pragma: no cover - locust 为 bench extras
    HttpUser = object  # type: ignore

    def between(*_a, **_k):  # type: ignore
        return None

    def task(_f=None, *_a, **_k):  # type: ignore
        return _f if callable(_f) else (lambda f: f)


_QUERIES = [
    "红烧肉怎么做", "番茄炒蛋做给3个人", "没有料酒可以用什么代替",
    "一周减脂餐怎么安排", "你好", "鱼香肉丝的做法",
]


def _load_eval_queries() -> list[str]:
    path = Path(__file__).resolve().parents[2] / "data" / "eval" / "golden_retrieval.jsonl"
    if not path.exists():
        return _QUERIES
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [d["query"] for d in data if d.get("query")]
    except Exception:  # noqa: BLE001
        return _QUERIES


class CookRagUser(HttpUser):
    wait_time = between(0.5, 2)
    host = "http://127.0.0.1:8000"
    _queries = _load_eval_queries()

    def _chat(self, q: str) -> None:
        with self.client.post("/v1/chat",
                              json={"message": q, "stream": False},
                              headers={"Content-Type": "application/json"},
                              catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"status {resp.status_code}")

    @task(4)
    def recipe_detail(self):
        self._chat(random.choice(self._queries) + "怎么做")

    @task(3)
    def recommend(self):
        self._chat("推荐几道" + random.choice(["家常菜", "下饭菜", "快手菜"]))

    @task(2)
    def portion(self):
        self._chat(random.choice(self._queries) + "做给3个人")

    @task(1)
    def mealplan(self):
        self._chat("一日三餐怎么安排")
