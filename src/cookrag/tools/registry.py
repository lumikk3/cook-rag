"""工具基类与注册表（规格书 5.4 / 14.7）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..common.models import Filters, ToolResult


class Tool(ABC):
    name: str
    description: str

    @abstractmethod
    async def run(self, **kwargs: Any) -> ToolResult: ...

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    async def call(self, name: str, **kwargs: Any) -> ToolResult:
        import time

        from ..common.logging import get_logger
        from ..common.retry import call_with_timeout
        from ..settings import get_settings
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error_type="E_TOOL_UNKNOWN", message=f"未知工具: {name}")
        timeout = get_settings().tool_timeout_s
        t0 = time.perf_counter()
        try:
            return await call_with_timeout(lambda: tool.run(**kwargs), timeout_s=timeout)
        except Exception as exc:
            # 工具失败必须留痕：此前异常直接冒到编排器，trace 里看不到是哪个工具、
            # 跑了多久，线上只能看到一个 504。
            get_logger("tools.registry").warning(
                "tool_call_failed", tool=name, timeout_s=timeout,
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                error=f"{type(exc).__name__}: {exc}"[:160])
            raise
        finally:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if elapsed_ms > 3000:
                get_logger("tools.registry").info(
                    "tool_call_slow", tool=name, elapsed_ms=elapsed_ms, timeout_s=timeout)


def make_filters(entities: Any, categories: list[str] | None = None) -> Filters:
    """从意图实体构造检索过滤条件。

    DECISION: 先校验再下传。抽取器会把「肉的硬菜」「扎实一点的」当成食材，
    这类词在语料里根本不存在，直接当 include_ingredients 会把召回打成 0。
    """
    known = _known_ingredients()
    ings: list[str] = []
    for raw in getattr(entities, "ingredients", []) or []:
        s = str(raw).strip()
        if not s or len(s) > 6:
            continue
        if s not in known and not any(s in k for k in known if len(k) >= len(s)):
            continue
        if s not in ings:
            ings.append(s)
    return Filters(
        include_ingredients=ings[:4],
        exclude_ingredients=getattr(entities, "exclusions", []) or [],
        category=categories or [],
        tools=getattr(entities, "tools", []) or [],
        max_time_minutes=getattr(entities, "time_limit", None),
    )


_KNOWN_ING: set[str] | None = None


def _known_ingredients() -> set[str]:
    global _KNOWN_ING
    if _KNOWN_ING is not None:
        return _KNOWN_ING
    import json

    from ..settings import get_settings
    path = get_settings().processed_dir / "recipes.jsonl"
    out: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for i in r.get("ingredients") or []:
                    n = str(i.get("name") or "").strip()
                    if 1 <= len(n) <= 6:
                        out.add(n)
    _KNOWN_ING = out
    return out


_REGISTRY: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = ToolRegistry()
        from .calc import CalcPortionTool
        from .meal import MealPlanTool
        from .memory import WriteMemoryTool
        from .recipe import GetRecipeByIdTool, PoolRecipesTool, SearchRecipesTool
        from .sql import SqlQueryTool
        from .substitute import ListSubstitutesTool
        from .web import WebSearchTool
        for t in [SearchRecipesTool(), GetRecipeByIdTool(), CalcPortionTool(),
                  ListSubstitutesTool(), WebSearchTool(), WriteMemoryTool(),
                  MealPlanTool(), PoolRecipesTool(), SqlQueryTool()]:
            _REGISTRY.register(t)
    return _REGISTRY
