"""社区发现与分层（方案 4.4 / 规格 10.5）。

相对 v1 的三处改动：
1. **停用词**：`df/N > stoplist_df_ratio` 的食材（盐、油、水…）标 `is_common`，
   边保留但不参与社区连边——否则 343 道菜被「盐」连成一坨，社区毫无区分度；
2. **边权**：`w(a,b) = Σ_shared log(N/df) / sqrt(deg(a)·deg(b))`，工具共享再乘 0.5；
3. **聚类**：gamma ∈ {0.6, 0.8, 1.0} 各跑一次，取「模块度最高且最小社区成员 ≥4」的一组。

仍然保持确定性（固定节点序、固定参数），两次运行社区 ID 完全一致。
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable

from . import schema


def _item_index(triples: list[dict]) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    """(食材→菜, 工具→菜, 菜集合)。停止词判定基于食材的 df。"""
    ing: dict[str, set[str]] = defaultdict(set)
    tool: dict[str, set[str]] = defaultdict(set)
    dishes: set[str] = set()
    for t in triples:
        if t.get("rel_type") == schema.USES:
            ing[t["tail"]].add(t["head"])
            dishes.add(t["head"])
        elif t.get("rel_type") == schema.NEEDS_TOOL:
            tool[t["tail"]].add(t["head"])
            dishes.add(t["head"])
    return ing, tool, dishes


def common_items(triples: list[dict], df_ratio: float = 0.20) -> set[str]:
    ing, tool, dishes = _item_index(triples)
    n = max(1, len(dishes))
    common = {k for k, v in ing.items() if len(v) / n > df_ratio}
    common |= {k for k, v in tool.items() if len(v) / n > df_ratio}
    return common


def build_dish_graph(triples: list[dict], df_ratio: float = 0.20
                     ) -> tuple[dict[str, dict[str, float]], set[str]]:
    """返回 (归一化加权邻接表, 停用词集合)。"""
    ing, tool, dishes = _item_index(triples)
    n = max(1, len(dishes))
    common = {k for k, v in ing.items() if len(v) / n > df_ratio}
    common |= {k for k, v in tool.items() if len(v) / n > df_ratio}

    strength: dict[str, float] = defaultdict(float)
    raw: dict[str, dict[str, float]] = {d: defaultdict(float) for d in sorted(dishes)}

    def accumulate(index: dict[str, set[str]], scale: float) -> None:
        for item, members in index.items():
            if item in common or len(members) < 2:
                continue
            df = len(members)
            if df <= 0:
                continue
            w = scale * math.log(n / df)
            if w <= 0:
                continue
            ms = sorted(members)
            for a in ms:
                strength[a] += w
                for b in ms:
                    if a != b:
                        raw[a][b] += w

    accumulate(ing, 1.0)
    accumulate(tool, 0.5)

    adj: dict[str, dict[str, float]] = {}
    for a, neigh in raw.items():
        row: dict[str, float] = {}
        for b, w in neigh.items():
            denom = math.sqrt(max(strength.get(a, 0.0), 1e-9) * max(strength.get(b, 0.0), 1e-9))
            if denom > 0:
                row[b] = w / denom
        adj[a] = row

    # 孤立点（只用盐和油）单独成社区，避免被丢弃后 L0 覆盖不全
    for d in sorted(dishes):
        adj.setdefault(d, {})
    return adj, common


def _modularity(adj: dict[str, dict[str, float]], comm: dict[str, int],
                gamma: float, m2: float) -> float:
    """标准模块度 Q = Σ_c [ (内部边权/2m) - (该社区度数和/2m)² ]。

    第一版用的是逐边 (w - γ k_a k_b / 2m) 再除 m 的形式，系数与标准式差一档，
    同一批社区算出来的 Q 偏低，也没法和论文/工具的数对比。γ 只影响聚类时的
    收益函数，落到报告里的 Q 用标准式。
    """
    if m2 <= 0:
        return 0.0
    internal: dict[int, float] = defaultdict(float)
    degree_sum: dict[int, float] = defaultdict(float)
    for a, neigh in adj.items():
        degree_sum[comm[a]] += sum(neigh.values())
        for b, w in neigh.items():
            if comm[a] == comm[b] and a < b:
                internal[comm[a]] += w
    q = 0.0
    for c, deg in degree_sum.items():
        q += 2 * internal.get(c, 0.0) / m2 - (deg / m2) ** 2
    return q


def _local_move(g: dict[str, dict[str, float]], deg: dict[str, float], m2: float,
                gamma: float, max_passes: int = 12) -> dict[str, str]:
    """局部移动：把节点挪到让模块度增益最大的邻居社区。

    ΔQ(C) = k_i,in(C) - γ·k_i·Σ_tot(C)/(2m)，比较前先把节点从原社区摘出来。
    `deg` 由调用方逐层传下来（聚合后的超节点度数和不能靠邻接表重算，
    内部边的权重会丢，导致大社区度数和偏小、把所有节点都吸过去）。
    """
    nodes = sorted(g)
    comm = {n: n for n in nodes}
    tot: dict[str, float] = {n: deg.get(n, 0.0) for n in nodes}
    for _ in range(max_passes):
        moved = False
        for n in nodes:
            cur = comm[n]
            kin: dict[str, float] = defaultdict(float)
            for nb, w in g[n].items():
                if nb != n:
                    kin[comm[nb]] += w
            tot[cur] -= deg[n]
            best, best_gain = cur, kin.get(cur, 0.0) - gamma * deg[n] * tot[cur] / m2
            for c, w in kin.items():
                if c == cur:
                    continue
                gain = w - gamma * deg[n] * tot[c] / m2
                if gain > best_gain + 1e-9 or (abs(gain - best_gain) <= 1e-9 and c < best):
                    best, best_gain = c, gain
            comm[n] = best
            tot[best] += deg[n]
            if best != cur:
                moved = True
        if not moved:
            break
    return comm


def _renumber(comm: dict[str, int]) -> dict[str, int]:
    mapping: dict[int, int] = {}
    next_id = 0
    for n in sorted(comm):
        c = comm[n]
        if c not in mapping:
            mapping[c] = next_id
            next_id += 1
    return {n: mapping[c] for n, c in comm.items()}


def _sizes(comm: dict[str, int]) -> dict[int, int]:
    out: dict[int, int] = defaultdict(int)
    for c in comm.values():
        out[c] += 1
    return dict(out)


def _connected_components(adj: dict[str, dict[str, float]]) -> dict[str, int]:
    color: dict[str, int] = {}
    cid = 0
    for start in sorted(adj):
        if start in color:
            continue
        stack = [start]
        while stack:
            n = stack.pop()
            if n in color:
                continue
            color[n] = cid
            stack.extend(adj[n])
        cid += 1
    return color


def _merge_small(comm: dict[str, int], adj: dict[str, dict[str, float]],
                 min_size: int = 4) -> dict[str, int]:
    """把过小的社区并进「边权联系最强」的邻居社区。

    v1 的做法是「最小社区 <4 就丢掉这组 gamma」，实测三个 gamma 全被丢掉，
    最后退化成一个覆盖 93% 的大连通分量（社区等于没分）。这里改成先聚类再收敛小社区。
    """
    while True:
        sizes = _sizes(comm)
        if len(sizes) <= 1:
            return _renumber(comm)
        small = min(sizes, key=lambda c: (sizes[c], c))
        if sizes[small] >= min_size:
            return _renumber(comm)
        members = [n for n, c in comm.items() if c == small]
        weights: dict[int, float] = defaultdict(float)
        for n in members:
            for nb, w in adj.get(n, {}).items():
                if comm.get(nb) != small:
                    weights[comm[nb]] += w
        if weights:
            target = max(weights.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        else:
            others = {c: s for c, s in sizes.items() if c != small}
            target = max(others.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        for n in members:
            comm[n] = target


def _louvain(adj: dict[str, dict[str, float]], gamma: float,
             max_levels: int = 6) -> dict[str, str]:
    """Louvain：局部移动 → 社区聚合 → 再移动，直到没有合并。

    只做局部移动（第一版）会把所有菜并成一块；聚合这一步才是模块度能上去的原因。
    聚合时必须把每个超节点的度数和单独带下去（内部边不写进邻接表），否则度数和会偏小。
    """
    labels = {n: n for n in adj}
    cur: dict[str, dict[str, float]] = {n: dict(v) for n, v in adj.items()}
    deg = {n: sum(v.values()) for n, v in cur.items()}
    m2 = sum(deg.values()) or 1.0
    for _ in range(max_levels):
        comm = _local_move(cur, deg, m2, gamma)
        if len(set(comm.values())) == len(comm):
            break
        agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for a, neigh in cur.items():
            for b, w in neigh.items():
                ca, cb = comm[a], comm[b]
                if ca != cb:
                    agg[ca][cb] += w
        new_deg: dict[str, float] = defaultdict(float)
        for n, d in deg.items():
            new_deg[comm[n]] += d
        widened = {k: dict(v) for k, v in agg.items()}
        for k in new_deg:
            widened.setdefault(k, {})
        # 对称补齐：聚合后只写了单向边会让度数和偏小
        for a, neigh in widened.items():
            for b, w in neigh.items():
                widened.setdefault(b, {})
                widened[b].setdefault(a, w)
        labels = {n: comm[labels[n]] for n in labels}
        cur, deg = widened, dict(new_deg)
    return labels


def detect_with_stats(triples: list[dict], df_ratio: float = 0.20) -> dict:
    adj, common = build_dish_graph(triples, df_ratio)
    if not adj:
        return {"communities": [], "modularity": 0.0, "gamma": None,
                "n_common": 0, "min_size": 0, "max_share": 0.0}
    degree = {n: sum(w.values()) for n, w in adj.items()}
    m2 = sum(degree.values())
    best: dict[str, int] | None = None
    best_q = -1.0
    best_gamma: float | None = None
    for gamma in (0.6, 0.8, 1.0):
        comm = _merge_small(_renumber(_louvain(adj, gamma)), adj, min_size=4)
        sizes = _sizes(comm)
        if sizes and min(sizes.values()) < 4:
            continue
        q = _modularity(adj, comm, gamma, m2)
        if q > best_q:
            best_q, best, best_gamma = q, comm, gamma
    if best is None:
        best, best_gamma = _renumber(_connected_components(adj)), None
        best_q = _modularity(adj, best, 1.0, m2)
    groups: dict[int, list[str]] = defaultdict(list)
    for n, c in best.items():
        groups[c].append(n)
    communities = [sorted(v) for v in sorted(groups.values(), key=lambda x: (-len(x), x[0]))]
    n = max(1, sum(len(g) for g in communities))
    return {
        "communities": communities,
        "modularity": round(best_q, 4),
        "gamma": best_gamma,
        "n_common": len(common),
        "common": sorted(common),
        "min_size": min((len(g) for g in communities), default=0),
        "max_share": round(max((len(g) for g in communities), default=0) / n, 4),
    }


def detect_communities(triples: list[dict], df_ratio: float = 0.20) -> list[list[str]]:
    return detect_with_stats(triples, df_ratio)["communities"]


def community_id(members: Iterable[str]) -> str:
    key = ",".join(sorted(members))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def build_hierarchy(communities: list[list[str]]) -> dict[str, list[list[str]]]:
    """L0 = 叶子社区；L1/L2 自底向上合并（L2 落在 3–8 个）。"""
    l0 = sorted(communities, key=len, reverse=True)
    l1 = _merge_to(l0, target=(10, 20))
    l2 = _merge_to(l1, target=(3, 8))
    return {"L0": l0, "L1": l1, "L2": l2}


def build_hierarchy_with_l0_ids(groups_l0: list[list[str]]) -> dict[str, list[list[str]]]:
    """层级合并但保留 L0 原始分组（不重排），L1/L2 只做成员并集。

    L1 不沿用「10–20」这个固定区间：语料只有 13 个 L0 时，10–20 会让 L1 与 L0
    完全重合，中间层就白建了。这里取「L0 的 60%，且严格少于 L0 个数」。
    """
    l0 = [sorted(g) for g in groups_l0]
    cap_hi = max(4, len(l0) - 1)
    l1_lo = max(3, min(10, int(len(l0) * 0.6)))
    l1 = _merge_to(l0, target=(min(l1_lo, cap_hi), cap_hi))
    if len(l1) >= len(l0) and len(l0) > 4:
        l1 = _merge_to(l0, target=(max(3, len(l0) // 2), max(4, len(l0) - 1)))
    l2 = _merge_to(l1, target=(3, 8))
    return {"L0": l0, "L1": l1, "L2": l2}


def _merge_to(groups: list[list[str]], target: tuple[int, int]) -> list[list[str]]:
    sets: list[set[str]] = [set(g) for g in groups]
    while len(sets) > target[1]:
        sets.sort(key=len)
        a, b = sets.pop(0), sets.pop(0)
        sets.append(a | b)
    while len(sets) < target[0] and len(sets) > 1:
        sets.sort(key=len, reverse=True)
        big = sorted(sets.pop(0))
        half = len(big) // 2 or 1
        sets.append(set(big[:half]))
        sets.append(set(big[half:]))
    return [sorted(s) for s in sets]