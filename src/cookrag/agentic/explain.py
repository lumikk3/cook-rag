"""自解释（P0）：回答「为什么先推荐这道」。

规则必须窄。同时满足两个条件才拦：
① 追问锚点：为什么 / 为啥 / 凭什么 / 第一位 / 刚才那道 / 上一道 …
② 决策对象：推荐 / 排序 / 候选 / 名次 / 首选 / 这道 / 排在前，或直接点名快照里的菜

只满足锚点、不涉及排序的，属于真知识问答（「为什么焯水要冷水下锅」），必须放行给检索，
否则会把一类本来答得对的问题吞进解释分支——那是新增错误，不是修错误。

解释内容全部来自当轮决策快照（候选、位次、通道、重排分、judge 结论、约束），
不重新检索、不调大模型，所以说法和上一轮一定一致。
"""
from __future__ import annotations

import re

# ① 追问锚点
_ANCHOR = re.compile(
    r"(为什么|为啥|凭什么|怎么会是|怎么是|第一位|排第一|排在最前|第一个|首选|"
    r"刚才那道|刚才那个|上一道|之前那道|你说的那道)")
# ② 决策对象（不含菜名时用）
_OBJECT = re.compile(
    r"(推荐|排序|排名|候选|名次|先给|先推|第一|首选|这道|那道|排在前|前面那道|"
    r"这个答案|这个结果|这样答|这么答|这句回答|这样的回答)")
# 明确的知识问答信号：命中了就别当解释请求
_KB_SIGNAL = re.compile(
    r"(焯水|焯|油温|火候|下锅|勾芡|腌制|发面|为什么.{0,6}(会|要)(粘|糊|腥|柴|老|苦|酸|发黑))")
_CHANNEL_TEXT = {"vector": "语义检索", "keyword": "关键词检索", "graph": "图谱检索",
                 "colbert": "词级晚交互", "pool": "类目池取样", "web": "联网检索"}
# 「推荐这道」「凭什么它第一」里的代词不是菜名，别当成「你说的那道我没给」
_PRONOUNS = {"这道", "那道", "这个", "那个", "这道菜", "那个菜", "它", "啥", "什么",
             "排名", "排序", "推荐", "第一", "首位", "候选"}


def is_explain_request(query: str, snapshot: dict | None) -> bool:
    q = query or ""
    if not _ANCHOR.search(q):
        return False
    if _KB_SIGNAL.search(q) and not re.search(r"(推荐|排序|排名|候选|名次|第一)", q):
        return False
    if _OBJECT.search(q):
        return True
    for c in (snapshot or {}).get("candidates") or []:
        name = str(c.get("name") or "")
        if len(name) >= 2 and name in q:
            return True
    return False


def _names(snapshot: dict) -> list[str]:
    return [str(c.get("name") or "") for c in snapshot.get("candidates") or [] if c.get("name")]


def _known_dish_in(query: str) -> str | None:
    """问句里出现的语料内菜名（取最长），用来判断「你问的那道我上轮根本没给」。"""
    try:
        from ..intent.classifier import _load_dish_names
        names = _load_dish_names()
    except Exception:  # noqa: BLE001
        return None
    hits = [n for n in names if len(n) >= 2 and n in query]
    return max(hits, key=len) if hits else None


def explain(query: str, snapshot: dict | None) -> tuple[str, bool]:
    """返回 (回答文本, 是否解释成功)。刻意用确定性模板，不让模型自由发挥。"""
    if not snapshot:
        return ("我这边没留下上一轮的推荐记录（可能换了会话或服务重启过），"
                "所以没法说清当时为什么那么排。你告诉我想说的是哪道菜，我重新看一眼它的检索情况再解释。",
                False)

    cands = [c for c in (snapshot.get("candidates") or []) if c.get("name")]
    if not cands:
        return ("上一轮没有留下候选列表，只有一句结论，没法逐条解释排序理由。"
                "你把想问的那道菜名发我，我重新查一遍它的检索情况。", False)

    # 用户点名的是哪一道：先在问句里找菜名，找不到就默认问「第一位」
    target = None
    for c in cands:
        name = str(c.get("name"))
        if len(name) >= 2 and name in query:
            target = c
            break
    if target is None and re.search(r"(第二位|第二|后面|其他的|别的|其余)", query):
        target = cands[1] if len(cands) > 1 else cands[0]
    asked_name = None
    if target is None:
        m = re.search(r"(?:推荐|点名|吃|换成|改成|说的是|问的是)([一-龥]{2,6})", query)
        if m and m.group(1) not in _PRONOUNS:
            asked_name = m.group(1)
    if target is None and not asked_name:
        known = _known_dish_in(query)
        if known and known not in _names(snapshot):
            asked_name = known
    if target is None and asked_name:
        return (f"上一轮我给出的候选里没有「{asked_name}」，我排的是：{'、'.join(_names(snapshot))}。"
                f"你说的可能不在这批里，也可能记混了——你确认一下是哪道，我再解释它为什么排在那个位置。",
                False)
    if target is None:
        target = cands[0]
    # 「推荐了哪一道」由答案正文决定：模型可能先夸列表里第二道，
    # 这时默认解释对象应该是它，而不是列表第一名，否则解释跟用户看到的答案对不上。
    if target is not None and not any(str(c.get("name")) in query for c in cands):
        rec = snapshot.get("recommended")
        if rec:
            for c in cands:
                if str(c.get("name")) == str(rec):
                    target = c
                    break

    rank = int(target.get("rank") or 1)
    chans = [_CHANNEL_TEXT.get(str(x), str(x)) for x in (target.get("channels") or [])]
    name = str(target.get("name") or "")
    if name and name in query:
        head = f"说说「{name}」：它当时排在第 {rank} 位，理由是可查的这几条："
    elif name:
        head = f"我首先给你的是「{name}」，它当时排在第 {rank} 位，理由是可查的这几条："
    else:
        head = f"上一轮我把它排在第 {rank} 位，理由是可查的这几条："
    lines = [head]

    facts: list[str] = []
    if chans:
        if len(chans) == 1:
            facts.append(f"它在「{chans[0]}」这一路里被召回到了")
        else:
            facts.append("它在" + "、".join(chans) + "里都被召回到了")
    score = target.get("score")
    if isinstance(score, (int, float)):
        facts.append(f"融合重排分 {float(score):.3f}" + ("（同批最高）" if rank == 1 else ""))
    judge = snapshot.get("judge") or {}
    if judge.get("verdict"):
        vmap = {"relevant": "与你的问题相关", "partial": "只算部分相关",
                "irrelevant": "与问题不相关"}
        facts.append("相关性判定认为" + vmap.get(str(judge["verdict"]), str(judge["verdict"])))
    cons = snapshot.get("constraints") or []
    if cons:
        # 不写「满足…」：约束里有「辣/重口」而推荐的偏偏是不辣那道时，这句话会自相矛盾
        facts.append("你当时提的条件是「" + "、".join(map(str, cons)) + "」，我是在这批候选里按它筛的")
    if not facts:
        facts.append("它是当轮候选里最贴合你描述的一道")
    for i, f in enumerate(facts, 1):
        lines.append(f"{i}. {f}")

    if rank > 1 and cands:
        lines.append(f"融合排序上它排第 {rank}，我在回答里先提它，是因为它更贴合你当时的条件。")
    lines.append("这条解释读的是上一轮留下的决策快照，没有重新检索，"
                 "所以和当时给你的结果是一致的。想换成别的口味，说一声我重新排。")
    return "\n".join(lines), True


def explain_top_dish(snapshot: dict | None) -> str:
    """快照里「实际推荐的那道」；没有就退回融合第一名。前端拿它渲染小提示。"""
    snap = snapshot or {}
    rec = snap.get("recommended")
    if rec:
        return str(rec)
    cands = [c for c in snap.get("candidates") or [] if c.get("name")]
    return str(cands[0]["name"]) if cands else ""


def tail_hint(snapshot: dict | None) -> str:
    """（保留）纯文本版提示，供脚本/离线渲染使用；线上走 hint 事件，不进答案正文。"""
    if not snapshot:
        return ""
    cands = [c for c in snapshot.get("candidates") or [] if c.get("name")]
    if not cands:
        return ""
    top = cands[0]
    chans = [_CHANNEL_TEXT.get(str(x), str(x)) for x in (top.get("channels") or [])]
    if len(chans) == 1:
        why = f"「{chans[0]}」这一路"
    elif chans:
        why = "、".join(chans)
    else:
        why = "检索"
    return f"\n\n> 为什么先给你「{top.get('name')}」：它在{why}里排到了前面。" \
           f"想知道更细的排序理由，直接问我就行。"
