"""构建「真实问法」评测集（人工撰写，不套模板）。

与 `golden_retrieval.jsonl` 的区别：
- 不是从菜名/模板批量生成的，而是按真人点菜、做菜时的说法手写；
- 覆盖口语、追问、约束组合、厨房常识和库外菜；
- 每条都写明 `source=author_written_realistic`，**不声称来自真实用户日志**；
- gold_ids 必须在 recipes.jsonl 中存在，构建时强校验。

产物：data/eval/real_user_queries.jsonl
用法：python scripts/build_real_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "eval" / "real_user_queries.jsonl"
RECIPES = REPO / "data" / "processed" / "recipes.jsonl"

R = {
    "hongshao": ["meat_dish/红烧肉/南派红烧肉", "meat_dish/红烧肉/简易红烧肉",
                 "meat_dish/徽派红烧肉/徽派红烧肉", "meat_dish/湖南家常红烧肉/湖南家常红烧肉"],
}

ROWS: list[dict] = [
    # ---- 明确菜名，但问的是细节/原理，不是「怎么做」 ----
    {"query": "红烧肉用五花肉还是前腿肉更好吃？", "kind": "explicit", "answerable": True,
     "gold_ids": R["hongshao"], "intent": "recipe_detail"},
    {"query": "土豆炖排骨要炖多久才烂糊", "kind": "explicit", "answerable": True,
     "gold_ids": ["meat_dish/土豆炖排骨/土豆炖排骨"], "intent": "recipe_detail"},
    {"query": "宫保鸡丁的花生米什么时候放才脆", "kind": "explicit", "answerable": True,
     "gold_ids": ["meat_dish/宫保鸡丁/宫保鸡丁"], "intent": "recipe_detail"},
    {"query": "酸梅汤熬完能放几天", "kind": "explicit", "answerable": True,
     "gold_ids": ["drink/酸梅汤/酸梅汤"], "intent": "recipe_detail"},
    {"query": "清蒸鲈鱼蒸几分钟，要不要提前腌", "kind": "explicit", "answerable": True,
     "gold_ids": ["aquatic/清蒸鲈鱼/清蒸鲈鱼"], "intent": "recipe_detail"},
    {"query": "回锅肉的肉片怎么切才不卷", "kind": "explicit", "answerable": True,
     "gold_ids": ["meat_dish/回锅肉/回锅肉"], "intent": "recipe_detail"},
    {"query": "可乐鸡翅收汁到什么程度", "kind": "explicit", "answerable": True,
     "gold_ids": ["meat_dish/可乐鸡翅"], "intent": "recipe_detail"},
    {"query": "麻婆豆腐用老豆腐还是嫩豆腐", "kind": "explicit", "answerable": True,
     "gold_ids": ["meat_dish/麻婆豆腐/麻婆豆腐"], "intent": "recipe_detail"},
    {"query": "水煮鱼最后泼油要几成热", "kind": "explicit", "answerable": True,
     "gold_ids": ["aquatic/水煮鱼"], "intent": "recipe_detail"},
    {"query": "糖醋排骨的糖醋比例", "kind": "explicit", "answerable": True,
     "gold_ids": ["meat_dish/糖醋排骨/糖醋排骨"], "intent": "recipe_detail"},
    {"query": "皮蛋瘦肉粥的米要提前泡吗", "kind": "explicit", "answerable": True,
     "gold_ids": ["soup/皮蛋瘦肉粥"], "intent": "recipe_detail"},
    {"query": "扬州炒饭用隔夜饭还是新饭", "kind": "explicit", "answerable": True,
     "gold_ids": ["staple/扬州炒饭/扬州炒饭"], "intent": "recipe_detail"},
    {"query": "地三鲜的茄子怎么不吸油", "kind": "explicit", "answerable": True,
     "gold_ids": ["vegetable_dish/地三鲜/地三鲜"], "intent": "recipe_detail"},
    {"query": "蒜蓉西兰花焯水多久", "kind": "explicit", "answerable": True,
     "gold_ids": ["vegetable_dish/蒜蓉西兰花"], "intent": "recipe_detail"},
    {"query": "蚂蚁上树粉丝泡多久", "kind": "explicit", "answerable": True,
     "gold_ids": ["meat_dish/蚂蚁上树"], "intent": "recipe_detail"},

    # ---- 口语/错别字/同义说法 ----
    {"query": "番茄炒蛋咋做才能出汤", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["vegetable_dish/西红柿炒鸡蛋"], "intent": "recipe_detail"},
    {"query": "想弄个酸辣土豆丝，刀工不行能用擦丝器吗", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["vegetable_dish/酸辣土豆丝"], "intent": "recipe_detail"},
    {"query": "凉拌黄瓜怎么拌才脆", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["vegetable_dish/凉拌黄瓜"], "intent": "recipe_detail"},
    {"query": "紫菜蛋花汤咋做不腥", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["soup/紫菜蛋花汤"], "intent": "recipe_detail"},
    {"query": "洋葱炒鸡蛋要放多少盐", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["vegetable_dish/洋葱炒鸡蛋/洋葱炒鸡蛋"], "intent": "recipe_detail"},
    {"query": "手撕包菜为啥要手撕", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["vegetable_dish/手撕包菜/手撕包菜"], "intent": "recipe_detail"},
    {"query": "咖喱肥牛用哪种咖喱块", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["meat_dish/咖喱肥牛/咖喱肥牛"], "intent": "recipe_detail"},
    {"query": "冬瓜酿肉的肉馅怎么调", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["meat_dish/冬瓜酿肉/冬瓜酿肉"], "intent": "recipe_detail"},
    {"query": "清炒花菜要不要焯水", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["vegetable_dish/清炒花菜"], "intent": "recipe_detail"},
    {"query": "皮蛋豆腐的酱汁怎么调", "kind": "paraphrase", "answerable": True,
     "gold_ids": ["vegetable_dish/皮蛋豆腐"], "intent": "recipe_detail"},

    # ---- 「我有什么」型 ----
    {"query": "家里有鸡腿肉和酸奶，能做啥", "kind": "ingredient", "answerable": True,
     "gold_ids": ["meat_dish/黄油鸡"], "intent": "recipe_recommend"},
    {"query": "只剩鸡蛋、西红柿和米饭，能凑一顿吗", "kind": "ingredient", "answerable": True,
     "gold_ids": ["vegetable_dish/西红柿炒鸡蛋", "staple/扬州炒饭/扬州炒饭"],
     "intent": "recipe_recommend"},
    {"query": "有土豆、茄子和青椒，想做地三鲜", "kind": "ingredient", "answerable": True,
     "gold_ids": ["vegetable_dish/地三鲜/地三鲜"], "intent": "recipe_recommend"},
    {"query": "冰箱里有五花肉和包菜，想炒个下饭菜", "kind": "ingredient", "answerable": True,
     "gold_ids": ["vegetable_dish/手撕包菜/手撕包菜", "meat_dish/回锅肉/回锅肉"],
     "intent": "recipe_recommend"},
    {"query": "买了牛腩，除了炖还能怎么做", "kind": "ingredient", "answerable": True,
     "gold_ids": ["meat_dish/西红柿牛腩/西红柿牛腩", "meat_dish/广式萝卜牛腩/广式萝卜牛腩",
                  "meat_dish/柱候牛腩/柱候牛腩"], "intent": "recipe_recommend"},
    {"query": "有虾和蒜，想做蒜蓉虾", "kind": "ingredient", "answerable": True,
     "gold_ids": ["aquatic/蒜蓉虾/蒜蓉虾"], "intent": "recipe_recommend"},
    {"query": "剩下半只鸡，想做个凉菜", "kind": "ingredient", "answerable": True,
     "gold_ids": ["meat_dish/凉拌鸡丝/凉拌鸡丝", "meat_dish/口水鸡/口水鸡"],
     "intent": "recipe_recommend"},
    {"query": "有豆腐和皮蛋，5 分钟能做什么", "kind": "ingredient", "answerable": True,
     "gold_ids": ["vegetable_dish/皮蛋豆腐"], "intent": "recipe_recommend"},
    {"query": "家里有排骨和玉米，想煲汤", "kind": "ingredient", "answerable": True,
     "gold_ids": ["soup/玉米排骨汤/玉米排骨汤", "soup/排骨山药玉米汤/排骨山药玉米汤"],
     "intent": "recipe_recommend"},
    {"query": "有速冻水饺，除了水煮还能怎么弄", "kind": "ingredient", "answerable": True,
     "gold_ids": ["breakfast/煎饺", "semi-finished/速冻水饺"], "intent": "recipe_recommend"},

    # ---- 多约束组合（真人最常见的说法） ----
    {"query": "两个人吃，一荤一素，半小时内搞定，不要辣", "kind": "constraint",
     "answerable": True, "intent": "recipe_recommend",
     "gold_ids": ["meat_dish/肉饼炖蛋", "meat_dish/凉拌鸡丝/凉拌鸡丝",
                  "vegetable_dish/蒜蓉西兰花", "vegetable_dish/清炒花菜"],
     "max_time": 30, "exclusions": ["辣", "辣椒"]},
    {"query": "三菜一汤，四个人，别太油腻", "kind": "constraint", "answerable": True,
     "intent": "meal_plan",
     "gold_ids": ["vegetable_dish/西红柿炒鸡蛋", "vegetable_dish/蒜蓉西兰花",
                  "soup/紫菜蛋花汤", "aquatic/清蒸鲈鱼/清蒸鲈鱼",
                  "vegetable_dish/凉拌黄瓜"]},
    {"query": "减脂期，高蛋白低油，半小时内吃上", "kind": "constraint", "answerable": True,
     "intent": "recipe_recommend",
     "gold_ids": ["meat_dish/凉拌鸡丝/凉拌鸡丝", "aquatic/清蒸鲈鱼/清蒸鲈鱼",
                  "vegetable_dish/蒜蓉西兰花", "soup/紫菜蛋花汤"], "max_time": 30},
    {"query": "家里有人不吃香菜，做个川菜，微辣", "kind": "constraint", "answerable": True,
     "intent": "recipe_recommend",
     "gold_ids": ["meat_dish/宫保鸡丁/宫保鸡丁", "meat_dish/麻婆豆腐/麻婆豆腐",
                  "meat_dish/回锅肉/回锅肉"], "exclusions": ["香菜"]},
    {"query": "给老人做，软烂一点，少盐，有肉有菜", "kind": "constraint", "answerable": True,
     "intent": "recipe_recommend",
     "gold_ids": ["meat_dish/肉饼炖蛋", "meat_dish/冬瓜酿肉/冬瓜酿肉",
                  "soup/山药南瓜炖鸡汤"]},
    {"query": "带饭上班，前一晚做好，第二天微波炉热，不要汤汤水水", "kind": "constraint",
     "answerable": True, "intent": "recipe_recommend",
     "gold_ids": ["meat_dish/香干肉丝", "meat_dish/可乐鸡翅",
                  "meat_dish/农家一碗香/农家一碗香"], "tools": ["微波炉"]},
    {"query": "周末请客，想做个硬菜撑场面，4 个人", "kind": "constraint", "answerable": True,
     "intent": "recipe_recommend",
     "gold_ids": ["aquatic/水煮鱼", "meat_dish/糖醋排骨/糖醋排骨",
                  "aquatic/混合烤鱼/烤鱼"]},
    {"query": "家里只有一个微波炉，能做什么饭", "kind": "constraint", "answerable": True,
     "intent": "recipe_recommend",
     "gold_ids": ["staple/微波炉腊肠煲仔饭/微波炉腊肠煲仔饭",
                  "breakfast/微波炉荷包蛋", "breakfast/微波炉蒸蛋"],
     "tools": ["微波炉"]},
    {"query": "想吃面，但不想揉面，15 分钟", "kind": "constraint", "answerable": True,
     "intent": "recipe_recommend",
     "gold_ids": ["staple/炒方便面/炒方便面", "semi-finished/半成品意面"],
     "max_time": 15},
    {"query": "早餐，10 分钟，有鸡蛋和面包", "kind": "constraint", "answerable": True,
     "intent": "recipe_recommend",
     "gold_ids": ["breakfast/太阳蛋", "breakfast/吐司果酱", "breakfast/鸡蛋三明治"],
     "max_time": 10},

    # ---- 厨房常识（tips） ----
    {"query": "油温几成热怎么判断", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/advanced/油温判断技巧"], "intent": "knowledge_query"},
    {"query": "炒糖色总是发苦怎么办", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/advanced/糖色的炒制", "condiment/简易版炒糖色"],
     "intent": "knowledge_query"},
    {"query": "肉怎么去腥", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/learn/去腥"], "intent": "knowledge_query"},
    {"query": "焯水是冷水下锅还是热水下锅", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/learn/学习焯水"], "intent": "knowledge_query"},
    {"query": "微波炉加热鸡蛋为什么会炸", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/learn/微波炉"], "intent": "knowledge_query"},
    {"query": "空气炸锅需要预热吗", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/learn/空气炸锅"], "intent": "knowledge_query"},
    {"query": "高压锅炖肉上汽后多久", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/learn/高压力锅"], "intent": "knowledge_query"},
    {"query": "生熟案板要分开吗", "kind": "knowledge", "answerable": True,
     "gold_ids": ["tips/learn/食品安全"], "intent": "knowledge_query"},

    # ---- 库里没有（应拒答/联网标注） ----
    {"query": "韩式炸鸡怎么做", "kind": "no_answer", "answerable": False, "gold_ids": [],
     "intent": "recipe_detail"},
    {"query": "惠灵顿牛排怎么做", "kind": "no_answer", "answerable": False, "gold_ids": [],
     "intent": "recipe_detail"},
    {"query": "泰式冬阴功汤怎么做", "kind": "no_answer", "answerable": False, "gold_ids": [],
     "intent": "recipe_detail"},
    {"query": "日式亲子丼怎么做", "kind": "no_answer", "answerable": False, "gold_ids": [],
     "intent": "recipe_detail"},
    {"query": "舒芙蕾怎么不塌", "kind": "no_answer", "answerable": False, "gold_ids": [],
     "intent": "recipe_detail"},
    {"query": "佛跳墙的家常做法", "kind": "no_answer", "answerable": False, "gold_ids": [],
     "intent": "recipe_detail"},
    {"query": "分子料理的球化技术怎么用", "kind": "no_answer", "answerable": False, "gold_ids": [],
     "intent": "knowledge_query"},
]


def main() -> None:
    ids = {json.loads(line)["dish_id"] for line in RECIPES.open(encoding="utf-8") if line.strip()}
    seen: set[str] = set()
    out = []
    for i, row in enumerate(ROWS, 1):
        q = row["query"]
        assert q not in seen, f"重复问句：{q}"
        seen.add(q)
        missing = [g for g in row["gold_ids"] if g not in ids]
        assert not missing, f"{q} 的 gold_ids 不存在：{missing}"
        out.append({
            "id": f"ru-{i:03d}",
            **row,
            "source": "author_written_realistic",
            "label_note": "人工撰写，非真实用户日志；gold 由作者按语料核对",
        })
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
                   encoding="utf-8")
    print(f"wrote {len(out)} rows -> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
