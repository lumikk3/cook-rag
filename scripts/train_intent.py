"""训练 FastText 意图模型（P2）：读 golden_intent_train.jsonl，落盘 models/fasttext_intent.bin，
并在测试集上打一份基础指标（训练侧自检，不替代评估流水线）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cookrag.intent import fasttext_model  # noqa: E402


def main() -> int:
    info = fasttext_model.train()
    print(json.dumps(info, ensure_ascii=False))
    test = Path(__file__).resolve().parents[1] / "data" / "eval" / "golden_intent_test.jsonl"
    rows = [json.loads(line) for line in test.open(encoding="utf-8") if line.strip()]
    ok = 0
    for r in rows:
        label, conf, margin, _ = fasttext_model.predict(r["query"])
        if label == r["label"]:
            ok += 1
    print(json.dumps({"n": len(rows), "acc": round(ok / max(len(rows), 1), 4)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
