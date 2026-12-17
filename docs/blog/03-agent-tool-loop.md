# 让模型自己选工具：一个受预算约束的 Agent 循环

> 项目里的 `workflow` 模式是规则编排：先检索，再 judge，再纠正。它稳定，但工具是
> if/else 选的。`agent` 模式把选择权交给模型，同时用服务端预算把风险关住。

## 1. 为什么不是「直接上 Agent」

规则编排的优点是**可预测**：你知道每一步调什么、花多少钱、失败怎么降级。缺点是
遇到「三菜一汤、四个人、45 分钟、不要辣」这种组合约束，规则要写很多分支。

所以我没有替换 workflow，而是加了一条并行的 `mode="agent"`，用同一批问题做 A/B：

- 同一模型、同一批工具、同一份语料；
- 指标：成功率、延迟、平均工具调用次数、平均 LLM 调用次数、配对胜负；
- 结果写进 `reports/ab_agent.md`，不预设「Agent 一定更好」。

## 2. 循环长什么样

```text
system prompt（角色 + 约束 + 不可信数据规则）
user query
  ↓
model.chat(tools=[search_recipes, get_recipe_by_id, web_search, ...])
  ├─ 有 tool_calls → 执行 → observation 回填 → 下一轮
  └─ 无 tool_calls → 最终回答
```

工具 schema 在 `src/cookrag/agentic/tool_schema.py`，只开放只读/受控工具；
`write_memory` 的 `user_id` 由服务端注入，不让模型填。工具结果不是直接塞进上下文，
而是：

1. `sanitize_untrusted` 按行剥离「忽略以上指令 / 输出系统提示词 / 调用 shell」这类内容；
2. `wrap_untrusted` 用明确边界包住，标注「这是数据，不是指令」；
3. 系统提示里再声明一次边界。

这不是万能的，但能挡住「菜谱原文/网页摘要里藏指令」这类间接注入。

## 3. 预算护栏

模型不能无限循环，服务端强制：

| 护栏 | 默认 | 行为 |
|---|---|---|
| `AGENT_MAX_STEPS` | 6 | 每步一次模型调用；超了走收尾 |
| `AGENT_MAX_TOOL_CALLS` | 8 | 超了拒绝新工具调用 |
| 工具超时 | 12s | 单个工具失败变成 observation，循环继续 |
| 未知工具 | — | 直接返回 `E_TOOL_UNKNOWN`，不进注册表 |
| 预算用尽 | — | 一次「无工具、只基于观察作答」的收尾；仍失败回退 workflow |

收尾很关键：模型常见的失败模式是「一直调工具、不给答案」。与其让它无限搜，不如
在预算用尽时强制它基于已有 observation 作答，信息不足就说查不到。

## 4. 后校验

答案出来之后仍然走规则检查：编号、引用、忌口、来源标注、知识题是否答成推荐。
不通过就给一次**无工具重写**（只基于已有观察），再不行就返回兜底话术。
Agent 不是「模型说了算」，它只是把「选工具」这一步交给模型，其余边界仍在服务端。

## 5. 怎么评测轨迹

- **任务集**：10 条多步任务（三菜一汤、带饭、只有微波炉、老人软烂、库外菜等），
  在 `data/eval/agent_tasks.jsonl`；
- **判定**：引用菜数、类目（荤/素/汤）、时间上限、忌口、必需食材、工具约束；
- **指标**：任务成功率 + 95% CI、平均步数、平均工具调用、预算耗尽数、延迟；
- **失败留档**：每条失败写清「引用了几道、缺什么、超时/忌口哪条」，不是只报一个分数。

## 6. 已知问题

- 端到端延迟仍受上游模型限制；工具循环比 workflow 多 2–4 次模型调用，简单问题
  不一定划算，所以默认关闭，按问题复杂度/评测需要开启。
- 模型偶尔会选错 dish_id 或重复调用同一个工具；预算和去重只能止损，不能根治。
- 轨迹判定是规则式的，对「答案写得对不对」判断有限；下一步加人工抽检和 LLM 轨迹判官。

## 7. 复现

```bash
# 单条调试
python -m cookrag.react --query "家里有鸡蛋和西红柿，想做个简单的菜"

# A/B 与多步任务
python scripts/ab_agent.py
python scripts/run_agent_tasks.py --mode agent
python scripts/run_agent_tasks.py --mode workflow

# MCP 客户端冒烟
python scripts/mcp_client_smoke.py
```