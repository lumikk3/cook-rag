"""实体归一（方案 4.3）：把「生抽（或酱油）」「白砂糖」这类写法收敛到稳定主键。

策略：
- 归一动作只做「无损」的事：全半角、去空格、去括号注释、去量词后缀；
- 别名映射只合并**同一东西的不同叫法**（油/食用油、盐/食盐、白糖/白砂糖）；
- 语义不同的一律不合并（生抽/老抽/酱油、淀粉/玉米淀粉/土豆淀粉），
  只在 `aliases` 里互相指认，供实体链接最长匹配用。
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

from ..settings import get_settings

# 明确同义的别名：别名 → 规范名
ALIAS_MAP: dict[str, str] = {
    "食用油": "油", "植物油": "油", "花生油": "油", "菜籽油": "油", "色拉油": "油",
    "食盐": "盐", "精盐": "盐",
    "白砂糖": "白糖", "砂糖": "白糖", "绵白糖": "白糖",
    "生抽酱油": "生抽", "老抽酱油": "老抽",
    "清水": "水", "温水": "水", "开水": "水", "热水": "水", "凉水": "水", "冷水": "水",
    "香葱": "葱", "小葱": "葱", "大葱": "葱",
    "老姜": "姜", "生姜": "姜",
    "大蒜": "蒜", "蒜瓣": "蒜", "蒜头": "蒜",
    "鸡蛋液": "鸡蛋", "蛋液": "鸡蛋",
    "玉米油": "油", "葵花籽油": "油", "橄榄油": "橄榄油",  # 橄榄油单列（风味不同）
    "料酒": "料酒", "黄酒": "料酒", "花雕酒": "料酒",
}

# 括号注释：中文/英文括号整段去掉（括号里通常是「或酱油」「可选」这类补充说明）
_PAREN = re.compile(r"[（(][^）)]{0,30}[）)]")
# 量词/修饰尾巴：「适量」「少许」以及预处理形态「碎|末|丝」。
# DECISION: 从 _TAIL 移除 片|块|段|丁 —— 它们是切形成分，常与完整食材名连写，
# 剥掉会改变食材本名（肉片→肉、鸡丁→鸡、五花肉薄片→五花肉薄），且在数词后产生残词
# （吐司两片→吐司两、香叶两片→香叶两）。真正的量词/单位类后缀（适量/少许）与
# 语料里主流的预处理形态（姜末→姜、蒜末→蒜、姜丝→姜）保留；
# 已知边界损失（芥末→芥、粉丝→粉）属别名表范畴，不靠后缀规则兜。
# 注意：norm 变更后需重建图：python scripts/build_graph.py --rebuild
_TAIL = re.compile(r"(适量即可|适量|少许|碎|末|丝)$")


def norm(name: str) -> str:
    """把原始用料名收敛成图里做主键的形式（幂等）。"""
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name)).strip()
    s = _PAREN.sub("", s)
    s = re.sub(r"\s+", "", s)
    s = ALIAS_MAP.get(s, s)
    s = _TAIL.sub("", s)
    return s or str(name).strip()


def aliases_of(name: str) -> list[str]:
    """该规范名在别名表里出现过的所有写法（不含自身），供实体链接用。"""
    n = norm(name)
    out = [k for k, v in ALIAS_MAP.items() if v == n and k != n]
    return sorted(set(out))


class MergeLog:
    """合并日志：每条 `from → to` 一行，可按文件回滚（规格 10.4）。"""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (get_settings().processed_dir / "merges.jsonl")
        self._buf: dict[tuple[str, str], dict] = {}

    def add(self, raw: str, canonical: str, rule: str = "alias") -> None:
        if not raw or not canonical or raw == canonical:
            return
        key = (raw, canonical)
        row = self._buf.get(key)
        if row:
            row["count"] += 1
            return
        self._buf[key] = {"from": raw, "to": canonical, "rule": rule, "count": 1,
                          "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}

    def flush(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for row in sorted(self._buf.values(), key=lambda r: (r["to"], r["from"])):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(self._buf)


def load_merge_log(path: Path | None = None) -> list[dict]:
    p = path or (get_settings().processed_dir / "merges.jsonl")
    if not p.exists():
        return []
    out = []
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out
