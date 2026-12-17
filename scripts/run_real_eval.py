"""运行真实问法评测，输出 JSON + Markdown。

用法：
  python scripts/run_real_eval.py                 # 生成抽样 20 条 + LLM judge
  python scripts/run_real_eval.py --gen-limit 30
  python scripts/run_real_eval.py --no-llm-judge  # 不跑 faithfulness/relevance
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cookrag.eval.real import render_markdown, run_real  # noqa: E402
from cookrag.settings import get_settings  # noqa: E402


async def main_async(args) -> dict:
    if not args.no_warmup:
        from cookrag.obs.warmup import warmup_all
        print("warmup:", await warmup_all(verbose=True), flush=True)
    return await run_real(get_settings().data_dir, gen_limit=args.gen_limit,
                          llm_judge=not args.no_llm_judge,
                          do_retrieval=args.only in ("all", "retrieval"),
                          do_generation=args.only in ("all", "generation"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-limit", type=int, default=20)
    ap.add_argument("--no-llm-judge", action="store_true")
    ap.add_argument("--out", default="reports/real_eval")
    ap.add_argument("--only", choices=["all", "retrieval", "generation"], default="all",
                    help="分段跑：先 retrieval 再 generation，最后合并，降低单进程内存/时长")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--stable-fast", action="store_true")
    args = ap.parse_args()
    if args.stable_fast:
        from cookrag.settings import get_settings as _gs
        s0 = _gs()
        os.environ["LLM_FAST_API_BASE"] = s0.llm_main_api_base
        os.environ["LLM_FAST_API_KEY"] = s0.llm_main_api_key
        os.environ["LLM_MODEL_FAST"] = s0.llm_model_main
        _gs.cache_clear()
    payload = asyncio.run(main_async(args))
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    md = render_markdown(payload)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
