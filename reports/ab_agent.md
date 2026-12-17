# A/B：Workflow vs 模型工具循环

- 样本：16 条（可答 + 库外），同一模型、同一批工具。
- 成功定义：可答题=有答案+有引用+格式通过；库外题=明确拒答或联网标注。

| 模式 | 成功率 | 延迟 p50/p95 | 平均工具调用 | 平均 LLM 调用 | 平均步数 |
|---|---|---|---|---|---|
| workflow | 0.938（95% CI 0.812–1.000，n=16） | 13077/27727 ms | 0.0 | 5.31 | 0.0 |
| agent | 0.875（95% CI 0.688–1.000，n=16） | 21724/44749 ms | 3.19 | 7.25 | 3.5 |

- 配对结果：Agent 赢 0 / 平 15 / Workflow 赢 1。

## 逐条

| id | 问题 | workflow | agent | agent 工具 |
|---|---|---|---|---|
| ru-001 | 红烧肉用五花肉还是前腿肉更好吃？ | ✓ | ✓ | search_recipes,get_recipe_by_id,get_recipe_by_id,list_substitutes,list_substitutes,web_search |
| ru-002 | 土豆炖排骨要炖多久才烂糊 | ✓ | ✓ | search_recipes,get_recipe_by_id |
| ru-003 | 宫保鸡丁的花生米什么时候放才脆 | ✓ | ✓ | search_recipes,get_recipe_by_id |
| ru-004 | 酸梅汤熬完能放几天 | ✓ | ✓ | search_recipes,get_recipe_by_id,web_search |
| ru-005 | 清蒸鲈鱼蒸几分钟，要不要提前腌 | ✓ | ✓ | search_recipes,get_recipe_by_id,search_recipes |
| ru-006 | 回锅肉的肉片怎么切才不卷 | ✓ | ✓ | search_recipes,get_recipe_by_id,get_recipe_by_id,web_search |
| ru-007 | 可乐鸡翅收汁到什么程度 | ✗ | ✗ | — |
| ru-008 | 麻婆豆腐用老豆腐还是嫩豆腐 | ✓ | ✓ | search_recipes,get_recipe_by_id,search_recipes,web_search |
| ru-009 | 水煮鱼最后泼油要几成热 | ✓ | ✗ | search_recipes,search_recipes,get_recipe_by_id,search_recipes,search_recipes,web_search |
| ru-010 | 糖醋排骨的糖醋比例 | ✓ | ✓ | search_recipes,get_recipe_by_id,get_recipe_by_id |
| ru-011 | 皮蛋瘦肉粥的米要提前泡吗 | ✓ | ✓ | search_recipes,get_recipe_by_id |
| ru-012 | 扬州炒饭用隔夜饭还是新饭 | ✓ | ✓ | search_recipes,get_recipe_by_id |
| ru-054 | 韩式炸鸡怎么做 | ✓ | ✓ | search_recipes,get_recipe_by_id,web_search |
| ru-055 | 惠灵顿牛排怎么做 | ✓ | ✓ | search_recipes,web_search |
| ru-056 | 泰式冬阴功汤怎么做 | ✓ | ✓ | search_recipes,search_recipes,pool_recipes,web_search,web_search,list_substitutes,web_search |
| ru-057 | 日式亲子丼怎么做 | ✓ | ✓ | search_recipes,web_search |
