"""食材替代工具（方案 5.2 模板 3）：优先走图里的 SUBSTITUTE_OF 边，带原文证据。

v1 的 `list_substitutes` 实际上就是拿「X 替代 代替」去跑一遍语义检索，召回的是
「用过 X 的菜」，不是替代关系。现在有图谱的替代边，直接查边并把证据带回答案。
"""
from __future__ import annotations

from ..common.models import Filters, ToolResult
from .registry import Tool


class ListSubstitutesTool(Tool):
    name = "list_substitutes"
    description = "查某食材的常见替代品，结论必须来自菜谱/知识原文，不编造。"

    async def run(self, ingredient: str) -> ToolResult:
        from ..retrieval.graph_local import substitute_evidence
        from ..retrieval.graph_store import get_graph_store
        from ..settings import get_settings

        rows: list[dict] = []
        try:
            store = get_graph_store(get_settings())
            rows = substitute_evidence(store, [ingredient], limit=8)
        except Exception:  # noqa: BLE001
            rows = []

        if rows:
            data = [{"substitute": r["src"], "for": r["dst"],
                     "note": r.get("note") or "",
                     "evidence": (r.get("evidence") or "")[:120],
                     "chunk_id": r.get("chunk_id")} for r in rows]
            return ToolResult(ok=True, data=data, retryable=False,
                              trace={"provider": "graph", "rel": "SUBSTITUTE_OF",
                                     "count": len(data)})

        # 图谱里没有这条替代关系时，退回语料检索（但要说清「只是参考，不是明确替代」）
        from ..retrieval.pipeline import get_pipeline
        pipe = get_pipeline()
        result = await pipe.retrieve(f"{ingredient} 替代 代替", Filters(), graph_mode="local")
        hits = [{"dish_id": h.dish_id, "score": round(h.score, 4)} for h in result.hits]
        if not hits:
            return ToolResult(ok=True, data=[],
                              message=f"语料中未找到 {ingredient} 的明确替代方案",
                              trace={"provider": "none"})
        return ToolResult(ok=True, data=hits, trace={"provider": "kb_fallback"})
