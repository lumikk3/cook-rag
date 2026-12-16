"""图存储双后端（方案 5.6）：Neo4j 优先，连不上自动切内存后端。

两个后端实现同一组语义（约束求解 / 两跳证据 / 替代 / 取证据 / 全局社区检索），
打分函数只写在 `local_score` 一处，避免「内存和 Neo4j 结果不一样」这类漂移。

降级不静默：切内存时返回 `backend="memory"` 并写 trace。
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..common.logging import get_logger
from ..graph import schema
from ..graph.normalize import norm
from ..settings import Settings, get_settings

log = get_logger("graph.store")


@dataclass
class LinkedEntities:
    ingredients: list[str] = field(default_factory=list)   # 归一后的 norm
    tools: list[str] = field(default_factory=list)
    techniques: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    flavors: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    method: dict[str, str] = field(default_factory=dict)   # 命中词 → alias|vector|llm

    @property
    def empty(self) -> bool:
        return not (self.ingredients or self.tools or self.techniques
                    or self.categories or self.flavors)

    def to_trace(self) -> dict:
        return {"ingredients": self.ingredients, "tools": self.tools,
                "techniques": self.techniques, "categories": self.categories,
                "flavors": self.flavors, "unresolved": self.unresolved[:6],
                "method": self.method}


@dataclass
class LocalResult:
    dish_scores: dict[str, float] = field(default_factory=dict)
    matched: dict[str, list[str]] = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    hops: dict[str, int] = field(default_factory=dict)
    pinned: list[str] = field(default_factory=list)
    backend: str = "memory"
    latency_ms: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class GlobalResult:
    dishes: list[tuple[str, float]] = field(default_factory=list)
    communities: list[dict] = field(default_factory=list)
    backend: str = "memory"
    latency_ms: float = 0.0
    notes: list[str] = field(default_factory=list)


def _hop_decay(cfg: dict) -> list[float]:
    got = cfg.get("hop_decay") or [1.0, 0.7, 0.5]
    return [float(x) for x in got]


def local_score(shared: int, weight_sum: float, n_include: int,
                hop: int, decay: list[float]) -> float:
    """候选菜得分：共享食材命中比例 + 边权，再按跳数衰减。"""
    base = shared / math.sqrt(max(1, n_include))
    w = 0.15 * weight_sum
    d = decay[min(max(hop, 1) - 1, len(decay) - 1)]
    return round((base + w) * d, 4)


# ---------------- 内存后端 ----------------
class MemoryGraphStore:
    backend = "memory"

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.cfg = settings.retrieval_cfg.get("graph", {})
        self._load()

    # ---- 装载 ----
    def _load(self) -> None:
        proc = self.s.processed_dir
        self.uses: dict[str, dict[str, float]] = {}
        self.ing_dishes: dict[str, set[str]] = {}
        self.by_label: dict[str, dict[str, set[str]]] = {
            schema.TOOL: {}, schema.TECHNIQUE: {}, schema.CATEGORY: {}, schema.FLAVOR: {}}
        self.edges_by_dish: dict[str, list[dict]] = {}
        self.subs: list[dict] = []
        self.ing_names: dict[str, str] = {}
        path = proc / "triples.jsonl"
        if path.exists():
            for line in path.open(encoding="utf-8"):
                if not line.strip():
                    continue
                t = json.loads(line)
                self._add(t)
        self.communities: list[dict] = []
        cpath = proc / "communities.json"
        if cpath.exists():
            try:
                data = json.loads(cpath.read_text(encoding="utf-8"))
                for level, groups in (data.get("hierarchy") or {}).items():
                    for g in groups:
                        self.communities.append({"level": level, "members": sorted(g)})
            except (json.JSONDecodeError, OSError):
                pass
        self.summaries: dict[str, dict] = {}
        for row in _load_summaries(proc):
            self.summaries[row["community_id"]] = row

    def _add(self, t: dict) -> None:
        rel = t.get("rel_type")
        if rel == schema.USES:
            self.uses.setdefault(t["head"], {})[t["tail"]] = float(
                (t.get("props") or {}).get("weight") or 1.0)
            self.ing_dishes.setdefault(t["tail"], set()).add(t["head"])
            self.ing_names[t["tail"]] = (t.get("props") or {}).get("name") or t["tail"]
        elif rel in self.by_label:
            self.by_label[rel].setdefault(t["tail"], set()).add(t["head"])
        elif rel == schema.SUBSTITUTE_OF:
            self.subs.append(t)
        if t.get("dish_id"):
            self.edges_by_dish.setdefault(t["dish_id"], []).append(t)

    # ---- 约束求解 ----
    def local_search(self, linked: LinkedEntities, include: list[str], exclude: list[str],
                     tools: list[str], techniques: list[str], categories: list[str],
                     k: int = 50) -> LocalResult:
        t0 = time.perf_counter()
        inc = [norm(x) for x in include if x]
        exc = [norm(x) for x in exclude if x]
        inc_set = set(inc)
        exc_set = set(exc)
        cand: set[str] | None = None
        for n in inc:
            dishes = self.ing_dishes.get(n, set())
            cand = set(dishes) if cand is None else (cand & dishes)
        if cand is None:
            cand = set(self.uses.keys())
        pools = [(self.by_label[schema.TOOL], tools),
                 (self.by_label[schema.TECHNIQUE], techniques),
                 (self.by_label[schema.CATEGORY], categories)]
        for index, wanted in pools:
            for w in wanted:
                hits = index.get(norm(w)) or index.get(str(w)) or set()
                if hits:
                    cand &= set(hits)
        out: dict[str, float] = {}
        matched: dict[str, list[str]] = {}
        decay = _hop_decay(self.cfg)
        for d in cand:
            ings = self.uses.get(d, {})
            if exc and (set(ings) & exc_set):
                continue
            # 「不吃辣」这类忌口落在口味/技法边上，只查食材会漏（会把辣菜当约束解）
            if exc_set:
                marks = {norm(e["tail"]) for e in self.edges_by_dish.get(d, [])
                         if e.get("rel_type") in (schema.HAS_FLAVOR, schema.USES_TECHNIQUE)}
                if marks & exc_set:
                    continue
            hit = sorted(set(ings) & inc_set)
            if inc and not hit:
                continue
            wsum = sum(ings[x] for x in hit)
            out[d] = local_score(len(hit) or 1, wsum, len(inc), 1, decay)
            matched[d] = [self.ing_names.get(x, x) for x in hit]
        top = dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))[:k])
        return LocalResult(dish_scores=top, matched={d: matched[d] for d in top},
                           pinned=list(top), backend=self.backend,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 1))

    # ---- 两跳证据 ----
    def evidence_for(self, dish_ids: list[str], limit: int = 50,
                     whitelist: tuple[str, ...] | None = None) -> list[dict]:
        wl = whitelist or schema.EXPAND_WHITELIST
        decay = _hop_decay(self.cfg)
        out: list[dict] = []
        for d in dish_ids:
            for e in self.edges_by_dish.get(d, []):
                if e.get("rel_type") not in wl:
                    continue
                out.append({"dish_id": d, "rel": e["rel_type"],
                            "tail": (e.get("props") or {}).get("name") or e["tail"],
                            "chunk_id": e.get("chunk_id"), "evidence": e.get("evidence"),
                            "hops": 1, "score": decay[0]})
        out.sort(key=lambda r: (-r["score"], r["dish_id"]))
        return out[:limit]

    # ---- 替代 ----
    def substitutes(self, terms: list[str], limit: int = 10) -> list[dict]:
        want = {norm(t) for t in terms if t}
        out = []
        for t in self.subs:
            if t["tail"] in want or t["head"] in want:
                out.append({"src": t["head"], "dst": t["tail"],
                            "chunk_id": t.get("chunk_id"),
                            "evidence": t.get("evidence"),
                            "note": (t.get("props") or {}).get("note")})
        return out[:limit]

    # ---- 实体词典 ----
    def vocabulary(self) -> dict[str, dict[str, str]]:
        """{surface → {label, norm}}，供实体链接最长匹配。"""
        out: dict[str, dict[str, str]] = {}
        for n, display in self.ing_names.items():
            for surface in {normalize_surface(display), n}:
                if surface:
                    out.setdefault(surface, {"label": schema.INGREDIENT, "norm": n})
        for rel, label in ((schema.NEEDS_TOOL, schema.TOOL),
                           (schema.USES_TECHNIQUE, schema.TECHNIQUE),
                           (schema.BELONGS_TO, schema.CATEGORY),
                           (schema.HAS_FLAVOR, schema.FLAVOR)):
            for name in self.by_label.get(rel, {}):
                if name:
                    out.setdefault(str(name), {"label": label, "norm": str(name)})
        return out

    # ---- 社区 ----
    def community_rows(self) -> list[dict]:
        rows = []
        for c in self.communities:
            cid = _cid(c["members"])
            meta = self.summaries.get(cid, {})
            rows.append({"community_id": cid, "level": c["level"],
                         "summary": meta.get("summary", ""),
                         "member_count": len(c["members"]),
                         "members": c["members"],
                         "key_dishes": meta.get("key_dishes", [])})
        return rows

    def stats(self) -> dict:
        return {"backend": self.backend, "dishes": len(self.uses),
                "ingredients": len(self.ing_dishes), "substitutes": len(self.subs),
                "communities": len(self.communities)}


# ---------------- Neo4j 后端 ----------------
class Neo4jGraphStore:
    backend = "neo4j"

    def __init__(self, settings: Settings) -> None:
        from neo4j import GraphDatabase
        self.s = settings
        self.cfg = settings.retrieval_cfg.get("graph", {})
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password),
            connection_timeout=2.0)

    def verify(self) -> bool:
        try:
            self._driver.verify_connectivity()
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("neo4j_unavailable", error=str(exc)[:120])
            return False

    def close(self) -> None:
        try:
            self._driver.close()
        except Exception:  # noqa: BLE001
            pass

    def local_search(self, linked: LinkedEntities, include: list[str], exclude: list[str],
                     tools: list[str], techniques: list[str], categories: list[str],
                     k: int = 50) -> LocalResult:
        t0 = time.perf_counter()
        inc = [norm(x) for x in include if x]
        exc = [norm(x) for x in exclude if x]
        cypher = (
            "MATCH (d:Dish {is_dish:true})-[u:USES]->(i:Ingredient) "
            "WHERE (size($include)=0 OR i.norm IN $include) "
            "  AND NOT EXISTS { MATCH (d)-[:USES]->(x:Ingredient) WHERE x.norm IN $exclude } "
            "  AND NOT EXISTS { MATCH (d)-[:HAS_FLAVOR|USES_TECHNIQUE]->(y) "
            "                   WHERE coalesce(y.norm, y.name) IN $exclude } "
            "  AND (size($tools)=0 OR EXISTS { MATCH (d)-[:NEEDS_TOOL]->(t:Tool) WHERE t.name IN $tools }) "
            "  AND (size($techs)=0 OR EXISTS { MATCH (d)-[:USES_TECHNIQUE]->(k2:Technique) WHERE k2.name IN $techs }) "
            "  AND (size($cats)=0 OR EXISTS { MATCH (d)-[:BELONGS_TO]->(c:Category) WHERE c.name IN $cats }) "
            "RETURN d.dish_id AS dish_id, count(DISTINCT i) AS shared, "
            "       collect(DISTINCT i.display)[..5] AS matched, "
            "       sum(coalesce(u.weight,1.0)) AS w "
            "ORDER BY shared DESC, w DESC LIMIT $k"
        )
        decay = _hop_decay(self.cfg)
        out: dict[str, float] = {}
        matched: dict[str, list[str]] = {}
        try:
            with self._driver.session() as s:
                rows = s.run(cypher, include=inc, exclude=exc, tools=tools,
                             techs=techniques, cats=categories, k=k).data()
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_local_failed", error=str(exc)[:140])
            return LocalResult(backend=self.backend, notes=[f"neo4j local 失败: {str(exc)[:60]}"])
        for r in rows:
            did = r["dish_id"]
            out[did] = local_score(int(r["shared"]), float(r["w"] or 0), len(inc), 1, decay)
            matched[did] = [m for m in (r.get("matched") or []) if m]
        top = dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))[:k])
        return LocalResult(dish_scores=top, matched={d: matched[d] for d in top},
                           pinned=list(top), backend=self.backend,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 1))

    def evidence_for(self, dish_ids: list[str], limit: int = 50,
                     whitelist: tuple[str, ...] | None = None) -> list[dict]:
        if not dish_ids:
            return []
        wl = list(whitelist or schema.EXPAND_WHITELIST)
        cypher = (
            "MATCH (d:Dish)-[r]->(e) WHERE d.dish_id IN $ids AND type(r) IN $wl "
            "RETURN d.dish_id AS dish_id, type(r) AS rel, coalesce(e.display,e.name,e.dish_id) AS tail, "
            "r.chunk_id AS chunk_id, r.evidence AS evidence LIMIT $k"
        )
        try:
            with self._driver.session() as s:
                rows = s.run(cypher, ids=dish_ids, wl=wl, k=limit).data()
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_evidence_failed", error=str(exc)[:120])
            return []
        decay = _hop_decay(self.cfg)
        return [{**r, "hops": 1, "score": decay[0]} for r in rows]

    def substitutes(self, terms: list[str], limit: int = 10) -> list[dict]:
        want = [norm(t) for t in terms if t]
        if not want:
            return []
        cypher = (
            "MATCH (a:Ingredient)-[s:SUBSTITUTE_OF]->(b:Ingredient) "
            "WHERE a.norm IN $terms OR b.norm IN $terms "
            "RETURN a.norm AS src, b.norm AS dst, s.chunk_id AS chunk_id, "
            "s.evidence AS evidence, s.note AS note LIMIT $k"
        )
        try:
            with self._driver.session() as s:
                return s.run(cypher, terms=want, k=limit).data()
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_substitute_failed", error=str(exc)[:120])
            return []

    def vocabulary(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        cypher = ("MATCH (i:Ingredient) RETURN i.norm AS n, i.name AS name, i.display AS display, "
                  "i.aliases AS aliases")
        try:
            with self._driver.session() as s:
                for r in s.run(cypher).data():
                    n = r.get("n") or ""
                    for surface in {r.get("name") or "", r.get("display") or "", n,
                                    *(r.get("aliases") or [])}:
                        surface = normalize_surface(surface)
                        if surface and n:
                            out.setdefault(surface, {"label": schema.INGREDIENT, "norm": n})
                for _rel, label in ((schema.NEEDS_TOOL, schema.TOOL),
                                   (schema.USES_TECHNIQUE, schema.TECHNIQUE),
                                   (schema.BELONGS_TO, schema.CATEGORY),
                                   (schema.HAS_FLAVOR, schema.FLAVOR)):
                    got = s.run(f"MATCH (n:{label}) RETURN n.name AS name").data()
                    for r in got:
                        if r.get("name"):
                            out.setdefault(str(r["name"]), {"label": label, "norm": str(r["name"])})
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_vocab_failed", error=str(exc)[:120])
        return out

    def community_rows(self) -> list[dict]:
        """社区 + 成员菜：全局检索要靠 members 把「方向」落成具体菜，
        只给 community_id 与摘要会得到一个空菜单。"""
        cypher = ("MATCH (m:Community) "
                  "OPTIONAL MATCH (m)-[:HAS_MEMBER]->(d:Dish) "
                  "RETURN m.community_id AS community_id, m.level AS level, "
                  "       m.summary AS summary, m.member_count AS member_count, "
                  "       collect(d.dish_id) AS members")
        try:
            with self._driver.session() as s:
                rows = s.run(cypher).data()
        except Exception as exc:  # noqa: BLE001
            log.warning("graph_community_failed", error=str(exc)[:120])
            return []
        out = []
        for r in rows:
            members = [m for m in (r.get("members") or []) if m]
            out.append({**r, "members": members,
                        "member_count": r.get("member_count") or len(members),
                        "key_dishes": []})
        return out

    def stats(self) -> dict:
        try:
            with self._driver.session() as s:
                d = s.run("MATCH (d:Dish) RETURN count(d) AS c").single()
                r = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()
            return {"backend": self.backend, "dishes": d["c"] if d else 0,
                    "relations": r["c"] if r else 0}
        except Exception:  # noqa: BLE001
            return {"backend": self.backend, "dishes": 0, "relations": 0}


# ---------------- 选择后端 ----------------
def _load_summaries(proc: Path) -> list[dict]:
    path = proc / "community_summaries.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _cid(members: list[str]) -> str:
    import hashlib
    return hashlib.sha256(",".join(sorted(members)).encode()).hexdigest()[:12]


_CACHE: dict[str, object] = {}


def get_graph_store(settings: Settings | None = None) -> MemoryGraphStore | Neo4jGraphStore:
    s = settings or get_settings()
    key = f"{s.neo4j_uri}|{s.retrieval_cfg.get('graph', {}).get('backend', 'auto')}"
    if key in _CACHE:
        return _CACHE[key]  # type: ignore[return-value]
    want = str(s.retrieval_cfg.get("graph", {}).get("backend", "auto"))
    store: MemoryGraphStore | Neo4jGraphStore
    if want in ("auto", "neo4j"):
        candidate = Neo4jGraphStore(s)
        if candidate.verify():
            store = candidate
            log.info("graph_backend_selected", backend="neo4j")
        else:
            candidate.close()
            store = MemoryGraphStore(s)
            log.warning("graph_backend_fallback", to="memory")
    else:
        store = MemoryGraphStore(s)
    _CACHE[key] = store
    return store


# ---------------- 实体链接 ----------------
def normalize_surface(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()
