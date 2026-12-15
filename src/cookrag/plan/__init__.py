"""配餐计划（规格书 T10 / 12.3）：DAG 建图 + 入度 0 并发调度 + 失败降级。"""
from .dag import MealPlanner, meal_name  # noqa: F401
