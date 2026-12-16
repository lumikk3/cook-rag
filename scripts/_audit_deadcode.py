"""一次性审计：找出 src/cookrag 里定义了但仓内没人引用的函数/类（疑似「写了没接」）。"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "cookrag"
CODE_DIRS = [ROOT / "src", ROOT / "scripts", ROOT / "tests", ROOT / "web" / "src"]


def code_files():
    out = []
    for d in CODE_DIRS:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix in {".py", ".ts", ".tsx", ".js"} and p.is_file():
                if "node_modules" in p.parts or "dist" in p.parts:
                    continue
                out.append(p)
    return out


files = code_files()
texts = {}
for f in files:
    try:
        texts[f] = f.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        pass

defs = []
for f in SRC.rglob("*.py"):
    tree = ast.parse(f.read_text(encoding="utf-8", errors="ignore"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.append((f.relative_to(SRC).as_posix(), node.name, node.lineno))

skip_names = {"main", "create_app", "run", "get_settings", "_load_recipes"}
unused = []
for rel, name, line in defs:
    if name.startswith("__"):
        continue
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    hits = 0
    for f, t in texts.items():
        if f == SRC / rel:
            # 自文件内除定义行外是否还有引用
            c = len(pat.findall(t))
            if c <= 1:
                continue
            hits += c - 1
        else:
            hits += len(pat.findall(t))
    if hits == 0:
        unused.append((rel, name, line))

print(f"files scanned: {len(files)}, defs: {len(defs)}, unreferenced: {len(unused)}")
for rel, name, line in sorted(unused):
    print(f"{rel}:{line}  {name}")
