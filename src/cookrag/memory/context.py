"""上下文预算器（规格书 T9 / 13.5）：按 app.yaml 预算裁剪 system/history/retrieval/tool。

会话历史读取、滚动摘要、代词补全在 memory/conversation.py，这里做统一出口，
调用方只依赖 memory.context 即可。
"""
from __future__ import annotations

from ..settings import get_settings
from .conversation import (  # noqa: F401  re-export
    last_dish,
    resolve_anaphora,
    rolling_summary,
    session_history,
    session_messages,
)


def estimate_tokens(text: str) -> int:
    """粗略 token 估计（中文 1 字≈1 token，英文 4 字符≈1 token），离线可用。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return cjk + other // 4


def trim_to_tokens(text: str, budget: int) -> str:
    """按 estimate_tokens 的同一口径把一段文本裁到预算内（保留开头）。"""
    if not text or budget <= 0 or estimate_tokens(text) <= budget:
        return text
    cjk = 0
    other = 0
    for i, ch in enumerate(text):
        if "\u4e00" <= ch <= "\u9fff":
            cjk += 1
        else:
            other += 1
        if cjk + other // 4 > budget:
            return text[:i]
    return text


class ContextBudget:
    def __init__(self) -> None:
        b = get_settings().app_cfg.get("budget", {})
        self.window = int(b.get("window_tokens", 8000))
        self.system = int(b.get("system_tokens", 800))
        self.memory = int(b.get("memory_tokens", 300))
        self.history = int(b.get("history_tokens", 2000))
        self.retrieval = int(b.get("retrieval_tokens", 2500))
        self.tool = int(b.get("tool_tokens", 800))
        self.output_reserve = int(b.get("output_reserve_tokens", 1200))
        self.compress_threshold = float(b.get("compress_threshold", 0.7))

    def build(self, *, system: str, memory: str, history: list[dict],
              retrieval: list[str], tool_obs: list[str]) -> dict:
        sys_t = min(estimate_tokens(system), self.system)
        mem_t = min(estimate_tokens(memory), self.memory)
        hist = self._trim(history, self.history, key=lambda m: m.get("content", ""))
        retr = self._trim([{"content": t} for t in retrieval], self.retrieval,
                          key=lambda m: m["content"])
        tools = self._trim([{"content": t} for t in tool_obs], self.tool,
                           key=lambda m: m["content"])
        used = sys_t + mem_t + estimate_tokens(" ".join(m["content"] for m in hist)) \
            + estimate_tokens(" ".join(m["content"] for m in retr)) \
            + estimate_tokens(" ".join(m["content"] for m in tools))
        ratio = used / self.window if self.window else 1.0
        return {
            "system": system, "memory": memory,
            "history": hist, "retrieval": [m["content"] for m in retr],
            "tool_obs": [m["content"] for m in tools],
            "used_tokens": used, "window_tokens": self.window,
            "need_compress": ratio > self.compress_threshold,
        }

    @staticmethod
    def _trim(items: list[dict], budget: int, key) -> list[dict]:
        out: list[dict] = []
        total = 0
        for it in reversed(items):  # 保留最近的
            t = estimate_tokens(key(it))
            if total + t > budget:
                break
            out.append(it)
            total += t
        out.reverse()
        return out
