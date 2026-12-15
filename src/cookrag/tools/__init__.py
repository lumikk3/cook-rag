"""tools 包：8 个工具（规格书 5.4 / T6），统一 ToolResult 契约，带超时与降级。"""
from .registry import Tool, ToolRegistry, get_registry  # noqa: F401
