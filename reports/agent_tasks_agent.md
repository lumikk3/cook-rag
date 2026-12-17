# 多步任务轨迹评测

- 模式：agent；n=10；成功率 0.800（95% CI 0.500–1.000）
- 平均步数 3.6；平均工具调用 5.9；预算耗尽 2 条；平均延迟 55208 ms

| id | 结果 | 引用 | 工具 | 失败原因 |
|---|---|---|---|---|
| at-01 | ✓ | 茭白炒肉, 清炒花菜, 蒜蓉空心菜, 紫菜蛋花汤 | search_recipes, search_recipes, search_recipes, search_recipes | — |
| at-02 | ✓ | 洋葱炒猪肉, 素炒豆角 | search_recipes, search_recipes, get_recipe_by_id, get_recipe_by_id | — |
| at-03 | ✓ | 麻辣减脂荞麦面, 白灼虾, 酱拌荞麦面, 蒜蓉空心菜 | search_recipes, get_recipe_by_id, search_recipes, get_recipe_by_id | — |
| at-04 | ✗ | 山药南瓜炖鸡汤, 冬瓜桑拿鸡, 排骨山药玉米汤 | search_recipes, search_recipes, get_recipe_by_id, get_recipe_by_id | 缺类目 vegetable_dish |
| at-05 | ✓ | 蒜苔炒肉末, 荷兰豆炒腊肠, 蒜蓉炒芹菜 | search_recipes, search_recipes, pool_recipes, pool_recipes | — |
| at-06 | ✓ | 微波炉腊肠煲仔饭, 微波炉蛋糕, 微波炉荷包蛋, 微波炉蒸蛋 | search_recipes, search_recipes, get_recipe_by_id, get_recipe_by_id | — |
| at-07 | ✓ | 鸡蛋三明治, 牛奶燕麦, 微波炉荷包蛋 | search_recipes, get_recipe_by_id, calc_portion, get_recipe_by_id | — |
| at-08 | ✓ | 冬瓜桑拿鸡, 煎烤羊排, 肉蟹煲 | pool_recipes, search_recipes, get_recipe_by_id, get_recipe_by_id | — |
| at-09 | ✗ | 西红柿土豆炖牛肉, 西红柿牛腩, 广式萝卜牛腩, 拔丝土豆 | search_recipes, search_recipes, get_recipe_by_id, get_recipe_by_id | 超时：[('广式萝卜牛腩', 150), ('柱候牛腩', 180)] |
| at-10 | ✓ | 空气炸锅脆皮现腌炸鸡, 教你10种家常韩式炸鸡的做法，外酥里嫩鲜香味美，好吃到舔手指_鸡翅_小火_胡椒粉, 韩国炸鸡火鸡面做法 - 今日头条, 韩式炸鸡是什么？甜辣酱做法 | GetCookMatch | search_recipes, web_search, get_recipe_by_id | — |
