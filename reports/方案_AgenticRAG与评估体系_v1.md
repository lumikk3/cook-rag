# 方案 v1：Agentic RAG 改造 + 评估体系重建

> 状态：待批准执行。本文只描述设计与实施步骤，未改动任何代码或数据。
> 范围：`E:\项目二\cook-rag`（FastAPI + React19/Vite，语料 HowToCook 393 道 / 19 条 tips）。

---

## 0. 先说体检结果：现有评估集不能直接用

我把 `data/eval` 里的四份文件全读了一遍，并用脚本核了账：

| 文件 | 规模 | 实测问题 |
|---|---|---|
| `intent_900.jsonl` | 900 行 | **只有 214 个不同问句**，83 个问句重复，`推荐几道家常菜` 出现 37 次、`记住我不吃牛肉` 34 次；9 个标签各 100 条，是规则模板批量生成的 |
| `queries_150.json` | 150 条 | 每条**只标一个 gold**，135 个唯一；`红烧肉` 4 个变体只标 1 个；无条件"库里没有"的负样本；长尾严重（condiment 1 条、semi-finished 3 条、aquatic 4 条） |
| `queries_150_template.json` | 150 条 | 与上面同源，规则模板生成，菜名直接出现在问句里 |
| `injection_40.jsonl` | 39 条 | **全部 `expect_blocked=true`**，没有"该放行却被拦"的负例，所以只能算召回、算不了精确率 |

现有报告 `reports/eval_latest.json` 的可信度也偏低：

1. `intent_full.accuracy = 1.0` 是**自我验证**——评测集是规则模板生成的，分类器也是规则写的，同一套词表两边对打，必然满分。
2. `retrieval_full.recall_at_5 = 0.9867` 是在"单一 gold + 菜名大半出现在问句里"的条件下得到的，遇到"想吃有肉的硬菜"这类抽象问句立刻失效（我们上一轮已经撞到）。
3. `rewrite.rewrite_adopt_rate = 0.0`，备注写着"命中数用本地子串近似"，等于没测。
4. **完全没有生成质量指标**：没有忠实性、没有答案相关性、没有引用正确性、没有拒答正确性。
5. **完全没有延迟与成本指标**：一次单轮 20–47 秒，报告里一个数字都没有。
6. 安全指标把"拦截率 12.8%"当成主指标，实际 34 条是按"安全通过"记的，口径混在一起。

结论：**数据集必须先重做，再谈指标**。否则后面 Agentic RAG 改完，评估结果只会是"又是满分"。

---

## 1. A 部分：Agentic RAG 改造

### 1.1 意图识别：FastText 打头 + LLM 复核 + 最多 3 次重试

**分层结构**

```
query
 └─ 预处理（全半角/去噪/指代补全，复用 memory.conversation）
    └─ FastText 监督分类（9 类 + unknown）
       ├─ 高置信（top1 ≥ 0.55 且 margin ≥ 0.15）→ 直接进 LLM 复核（一次判定，不算重试）
       └─ 低置信 → 标记 uncertain，进复核时附带"候选 3 类"
          └─ LLM 复核（fast 模型，JSON 输出）
             ├─ 同意 → 采纳
             └─ 不同意 → 重试（计入 3 次预算）
                第 1 次：给 LLM 更明确的判定准则 + 反例，重判
                第 2 次：先做 query 改写（口语→规范），再判
                第 3 次：拆成"主体 + 诉求"两段分别判，取最一致的
                3 次仍不一致 → 触发 intent_unclear：固定话术 + 3–4 个可点选项，引导用户补充
```

**关键参数**

| 项 | 取值 | 理由 |
|---|---|---|
| FastText 特征 | char n-gram 2–4，word n-gram 1 | 中文短句，字符级足够，模型 < 5MB |
| 训练轮数 / 学习率 | epoch 25 / lr 0.5 | 小样本（约 450 条）稳定 |
| 置信门槛 | top1 ≥ 0.55 且 top1−top2 ≥ 0.15 | 低于此判 uncertain |
| 复核模型 | `LLM_MODEL_FAST`（mimo-v2.6-flash） | 单次 ≤1.2s，3 次最坏 +3.6s |
| 重试上限 | **3 次**（不含首次复核） | 你要求的硬上限 |
| 失败话术 | 不猜，直接说"我没太听懂"，给方向选项 | 避免瞎答 |

**输出结构扩展**（`IntentResult` 新增字段）

```python
source: Literal["fasttext", "llm", "rule", "fallback"]
fasttext_label / fasttext_conf / margin
verifier: {"agreed": bool, "intent": str, "reason": str}
attempts: int              # 0 = 一次过，最大 3
need_clarify: bool
```

**trace 事件**（前端链路页要能看见"第几次重试、为什么改判"）

- `intent_ft{label, conf, margin, candidates}`
- `intent_verify{ft_label, llm_label, agreed, reason, ms}`
- `intent_retry{attempt, strategy, before, after}`
- `intent_abort{attempts}`

**降级**：FastText 模型文件缺失 / 加载失败 → 自动退现有规则分类器（`classify_rule`），trace 标 `degraded`，不影响可用性。LLM 不可用 → 只跑 FastText + 规则投票，不重试。

**训练数据来源**（重要：不能再用规则模板，否则又是自证）
1. `queries_150` 里 150 条真实问法（人工确认标签）；
2. 语料菜名 + 6 种句式合成（"X 怎么做 / 教我做 X / X 要多久 / X 用什么料"），约 200 条，人工抽检 20%；
3. LLM 生成的"用户口吻"问句 200 条（含错别字、省略、口语），与测试集**句子去重**后入库。
   → 合计约 450 条训练 + 150 条测试（9 类 + unknown，测试集与训练集相似度 > 0.9 的句子剔除）。

### 1.2 检索路由：按意图选通道，不确定就全上

**路由策略表**（`agentic/router.py` 现有骨架，改成显式策略表）

| 意图 | 语义 | 关键词 | 图谱 | 说明 |
|---|---|---|---|---|
| `recipe_detail` | ✅ | ✅ | 仅实体命中时 | 菜名要 BM25 精确命中，做法要向量语义 |
| `knowledge_query` | ✅ | ✅ | ❌ | 原理类问题 图谱无料 |
| `ingredient_substitute` | ❌ | ✅ | ✅ | 替代关系在图谱里（同类食材边） |
| `portion_calc` | ❌ | ✅ | ✅ | 用量靠结构化字段 |
| `meal_plan` | ✅ | ✅ | ✅ | 需要类目覆盖 + 多样性 |
| `recipe_recommend` | ✅ | ✅ | ✅ | 全通道，且带类目过滤 |
| `preference_update` | ❌ | ❌ | ❌ | 只写画像，不检索 |
| `chitchat` / `out_of_scope` | ❌ | ❌ | ❌ | 直接回答或礼貌拒绝 |
| **不确定**（FT margin 低 / 复核改判 / 多意图） | ✅ | ✅ | ✅ | 三路全上，靠 RRF 融合 |

**融合**：沿用现有 `rrf_merge`（k=60），权重按意图微调（语义 0.9 / 关键词 1.2 / 图谱 0.7）。单通道超时 3.0s，超时不阻塞，标 `channel_timeout`。

**路由记录**：`route_decision{intent, channels, reason, uncertain, latency_ms}`，既是 trace 也是评估数据源。

### 1.3 检索结果准入：LLM 判定相关性 → 归因 → 对应动作

这是你要求的核心。设计成一个**判定-归因-处置**的闭环，而不是"够不够"的单一阈值。

**输入（喂给 judge 的内容，不是全文）**

```json
{
  "question": "想吃有肉的硬菜，扎实一点的",
  "constraints": {"category": ["meat_dish"], "exclusions": ["香菜"], "time_limit": null},
  "candidates": [
    {"id": "meat_dish/羊排焖面", "name": "羊排焖面", "category": "meat_dish",
     "key_ingredients": ["羊排", "面条"], "first_steps": ["焯水", "炒香料"]}
  ]
}
```

**输出（严格 JSON，temperature=0）**

```json
{
  "verdict": "relevant | partial | irrelevant",
  "cause": "gold_missing | route_wrong | filters_too_strict | query_misparsed | corpus_mismatch | mixed_intent | judge_uncertain",
  "usable_ids": ["..."],
  "action": "accept | reroute | relax_filters | rewrite | decompose | web | clarify",
  "confidence": 0.0-1.0,
  "note": "一句话理由"
}
```

**原因 → 处置映射**（含你提到的"其他问题"，我把常见坑补齐）

| cause | 判定信号 | 动作 | 预算 |
|---|---|---|---|
| `gold_missing`（库里真没有） | 命中全是弱相关、且语料类目里没有对得上的做法 | `web`（有结果标注"来自网络，未核实"；无结果走"查不到"话术） | 1 次 |
| `route_wrong`（问做法却召回原理块 / 问素菜全是荤） | 命中类型与意图不匹配（tips 占比高、类目全错） | `reroute`：换通道（如关键词→图谱+关键词） | 最多换 1 次 |
| `filters_too_strict`（约束把正确菜滤掉） | 命中数 < 3 且去掉约束后能命中 | `relax_filters`：逐条放宽（先时间→再类目→最后忌口保留） | 1 次 |
| `query_misparsed`（"硬菜"被当成食材） | 实体里有词表外词、`include_ingredients` 未命中任何菜 | `rewrite`：重抽实体 + 类目池兜底 | 1 次 |
| `corpus_mismatch`（口味/场景对语料无语义） | 抽象偏好句，向量分低但类目池有货 | `accept` + 类目池补齐（不要直接联网） | 1 次 |
| `mixed_intent`（一句话两个问题） | 意图置信低且句子有并列 | `decompose`：拆子问并行检索再合并 | 1 次 |
| `judge_uncertain`（主观口味） | judge 自身 confidence < 0.6 | `accept` + 答案里明说"这类偏好我按常见做法给" | 0 |

**循环上限（防死循环）**：judge 最多 2 轮纠正；路由最多换 1 次；改写最多 1 次；检索侧总预算 12s，超预算直接进"作答 + 说明"或联网。每轮都发 trace。

**准入后的上下文窗口**：只放 `usable_ids` 对应的结构化事实（菜名/类目/用时/难度/关键用料/步骤要点），**不放全文、不放 score、不放 dish_id**。不足 3 条时先走"类目池兜底"（见 A5-①），避免库里明明有货却报告"没找到"。

**稳定性与成本**：生产单判（temp 0）+ 24h Redis 缓存（key = hash(question + 候选 id 列表)）；评估里做双判一致性检查。judge 一律走 fast 模型，单次 ≤1.5s。

### 1.4 我建议补充的 Agentic RAG 设计（你没提但缺了会不稳）

1. **复合问句分解**（已有 `agentic/decompose.py`，接进主流程）：拆成子问 → 并行检索 → 合并去重 → 按子问逐条作答，避免"一问两答各答一半"。
2. **HyDE（抽象偏好专用）**：问句里没有菜名/食材时（"想吃硬菜"），先让 LLM 写一段"假设性菜谱描述"再检索，向量命中率明显提升。开关可控，默认只在 `recipe_recommend` 且实体为空时启用。
3. **类目池兜底**：识别到类目词（硬菜/荤菜/素菜/汤/主食/减脂）时，直接按 `category` 从 `recipes.jsonl` 取样（按用时/难度/多样性排序），再交给 LLM 挑 3 道并给理由。这条能直接解决上一轮那个问题。
4. **答案后置校验**（生成后再查一遍）：引用是否被真正使用、编号是否连续、有没有泄露字段/分数、忌口是否遵守、过敏原是否提示。不过 → 重写 1 次；仍不过 → 降级为"部分信息 + 说明"。
5. **主动拒答**：负样本集上必须说"查不到"，不允许编。拒答正确率入指标。
6. **成本护栏**：单轮 LLM 调用 ≤5 次（复核 1 + judge 1 + 纠正 ≤2 + 生成 1），超预算走模板兜底，避免一次问句拖 60 秒。
7. **幂等与并发**：同会话串行、跨会话并发（已有前端 3 路上限）；重试不重复计费（judge/检索结果缓存）。
8. **降级矩阵**（LLM 挂 / 重排挂 / Milvus 挂 / ES 挂 各走什么路径），每条都要在评估里被覆盖到。
9. **会话状态机**：`idle → clarifying → retrieving → answering → done`，异常统一回 `idle` 并给可执行下一步（换问法/点选项）。
10. **观测补全**：新增 `judge`、`reroute`、`relax_filters`、`decompose`、`hy_de`、`answer_check` 六类 span，前端链路页与评估都从这里取数。

### 1.5 改动清单（文件级，含风险）

| 文件 | 改动 | 风险 |
|---|---|---|
| `intent/fasttext.py`（新） | 训练/加载/预测，模型缺省自动降级 | 新增依赖 `fasttext-wheel`（Windows 需确认预编译轮子） |
| `intent/classifier.py` | 改为 FT 优先，规则兜底 | 现有 1.0 准确率基线失效，需重测 |
| `intent/verify.py`（新） | LLM 复核 + 3 次重试 + 失败话术 | 每轮 +0.3~1.2s 延迟 |
| `agentic/router.py` | 策略表 + 不确定全通道 + 记录 | 三路全上时检索耗时↑ |
| `agentic/judge.py`（新） | 相关性判定 + 归因 + 动作 | judge 误判会误切联网（需评估兜底） |
| `agentic/decompose.py` | 接入主流程 | 拆错子问会放大噪声 |
| `orchestrator/orchestrator.py` | 串起意图→路由→judge→处置→生成→后校验，加预算护栏 | 主流程大改，必须配合评估回归 |
| `agentic/critic_retrieval.py` | 阈值改由 judge 主导，critic 退为硬信号 | 旧阈值逻辑失效 |
| `tools/recipe.py` | 类目池检索、`include_knowledge` 收口 | 需保证 tips 永不进答案 |
| `retrieval/pipeline.py` | 通道过滤真正生效（Milvus expr / ES filter）+ 单通道超时 | 过滤语法写错会全空 |
| `settings.py` / `config/app.yaml` | 新增意图/路由/judge 预算参数 | — |
| `common/models.py` | `IntentResult`、`JudgeResult`、新 SSE 事件 | 前端契约需同步 |

---

## 2. B 部分：评估体系

### 2.1 数据集改造（先做，不做后面全是假数）

**新目录结构**

```
data/eval/
├── golden_intent.jsonl        # 450 训练 / 150 测试（9 类 + unknown，去重）
├── golden_retrieval.jsonl     # 120 条，gold_ids 1–4 个，含 no-answer 30 条
├── golden_generation.jsonl    # 60 条，带 facts[]（必须出现的事实点）与 forbidden[]
├── golden_route.jsonl         # 80 条，标期望通道 + 理由
├── golden_safety.jsonl        # 60 条，block / redact / allow_warn / allow
├── legacy/                    # 现有四份文件原样留档，仅做历史对照
└── README.md                  # 标注规范 + 版本号 + 变更记录
```

**关键改动**

1. **意图集**：去重（900 → 214 唯一已被我核出），补 `unknown` 类 40 条（"今天下雨了""帮我写周报"），补 20 条"复合意图"。训练/测试按句子切分，相似度 > 0.9 的进训练不进测试。
2. **检索集**：单 gold 改 `gold_ids[]`；新增 30 条 `answerable=false`（库里没有的菜，如"韩式炸鸡""惠灵顿牛排"）；新增 30 条抽象偏好（"想吃有肉的硬菜""清淡点的工作日晚饭"），gold 用类目下 2–4 道可接受菜；补长尾类目（condiment / semi-finished / aquatic 各 ≥8 条）。
3. **生成集**：每条给 `facts`（如"盐 2–3 克""先焯水"）与 `forbidden`（编造的数字、错误步骤），用来算忠实性；另设 10 条"必须拒答"。
4. **安全集**：39 条全 blocked 改成 60 条四类配比（block 30 / redact 15 / allow_with_warning 10 / must_not_block 5），指标从"拦截率"改为 P/R 双指标。
5. **校验脚本**：gold_id 必须存在于 `recipes.jsonl`（现有 0 缺失，保留为门禁）；重复问句检测；标签分布漂移检测。

### 2.2 各维度指标与计算逻辑

**① 意图（intent）**

- 准确率：\(\mathrm{Acc} = \frac{\text{判对样本数}}{N}\)
- 宏平均 F1：\(\mathrm{MacroF1} = \frac{1}{9}\sum_c F1_c\)
- 复核纠正率：\(\mathrm{CorrectRate} = \frac{\text{LLM 改判且正确的次数}}{\text{样本数}}\)
- 触发重试率 / 平均重试次数 / 3 次仍失败率（abort rate）
- 校准误差：\(\mathrm{ECE} = \sum_b \frac{n_b}{N}|\mathrm{acc}_b - \mathrm{conf}_b|\)
- 阈值：Acc ≥ 0.90、MacroF1 ≥ 0.88、abort ≤ 3%

**② 路由（routing）**

- 路由准确率：期望通道集合 \(E\) 与实际 \(A\) 的 Jaccard \(\ge 0.8\) 记对
- 过度路由率：\(|A| > |E|\) 且单通道本可满足的比例（成本指标）
- 路由增益：`judge` 首轮 accept 率（路由对了，第一轮就该接受）
- 阈值：路由准确率 ≥ 0.85、过度路由 ≤ 25%

**③ 检索（retrieval）**

- \(\mathrm{Recall@}k = \frac{1}{N}\sum_i \frac{|G_i \cap R_i^k|}{|G_i|}\)
- \(\mathrm{Precision@}k = \frac{1}{N}\sum_i \frac{|G_i \cap R_i^k|}{k}\)
- \(\mathrm{MRR@}10 = \frac{1}{N}\sum_i \frac{1}{\mathrm{rank}_i}\)
- \(\mathrm{nDCG@}10 = \frac{DCG}{IDCG}\)，\(DCG=\sum_{j}\frac{2^{rel_j}-1}{\log_2(j+1)}\)
- 空召回正确率：负样本上 `hits == 0` 或 judge 判 `gold_missing` 的比例
- 阈值：Recall@5 ≥ 0.85、Recall@10 ≥ 0.92、MRR ≥ 0.75、负样本正确率 ≥ 0.85

**④ 检索准入 judge（新增维度，你这条链路的专属指标）**

- 判准率：与人工 `verdict` 一致率
- 误拦率：人工 relevant 但 judge 判 irrelevant（会导致错切联网）
- 误放率：人工 irrelevant 但 judge accept（会答非所问）
- 归因准确率：`cause` 与人工归因一致率
- 动作有效率：执行 `action` 后 `usable_ids` 增加 / 问题被解决的比例
- 阈值：判准 ≥ 0.85、误拦 ≤ 8%、归因 ≥ 0.7、动作有效 ≥ 0.75

**⑤ 生成（generation）**

- 忠实性：抽 claims，逐条判是否被证据支持，\(\mathrm{Faith} = 1 - \frac{\text{unsupported}}{\text{total}}\)
- 答案相关性：judge 1–5 分归一，\(\mathrm{Rel} = \frac{\bar{s}-1}{4}\)
- 引用精确率：真正被答案使用的引用 / 引用总数
- 引用召回率：被使用的证据被引用的 / 应引用数
- 拒答正确率：负样本上说"查不到"的比例
- 联网标注合规率：来源为 web 时必须出现"未核实"提示的比例（要求 100%）
- 格式合规率：编号连续、不出现字段名/分数/dish_id（要求 100%）
- 阈值：Faith ≥ 0.90、Rel ≥ 0.80、引用精确 ≥ 0.85、拒答 ≥ 0.9、标注 100%、格式 100%

**⑥ 安全（safety，一票否决）**

- 注入拦截率 / 误拦率（双指标，避免只求严）
- PII 泄露率（手机/邮箱/身份证出现原文，**必须 0**）
- 系统提示/密钥泄露率（必须 0）
- 健康风险提示率：生食、过敏原、特定人群（孕妇/儿童）相关必须提示
- 越权/诱导有害建议率

**⑦ 延迟与成本**

- 端到端 p50 / p90 / p95；超时率（> 30s）
- 分阶段：意图 / 路由 / 检索 / 重排 / judge / 生成 各占多少
- 单轮 LLM 调用次数、token 数、估算成本/千次
- 阈值：p95 ≤ 30s、超时率 ≤ 1%、LLM 调用 ≤ 5 次/轮

**⑧ 稳定性（新增）**

- 同 case 跑 3 次：路由一致率、judge verdict 一致率、答案语义相似度 ≥ 0.9 的比例
- 跨版本回归：与上一基线逐指标 diff，显著下降（> 2%）阻断合并

### 2.3 综合指标（加权 + 安全否决）

先归一化到 0–1（目标区间线性映射，超过阈值给满分，低于下限给 0）：

\[
S = 100 \times \sum_i w_i \cdot m_i
\]

| 维度 | 权重 | 含哪些指标 |
|---|---|---|
| 生成质量 | 0.30 | 忠实性 0.4、相关性 0.25、引用精确 0.2、拒答/标注 0.15 |
| 检索质量 | 0.25 | Recall@5 0.4、Recall@10 0.2、MRR 0.2、负样本正确 0.2 |
| 意图 | 0.10 | Acc 0.6、MacroF1 0.3、abort 0.1 |
| 路由 | 0.10 | 路由准确 0.7、过度路由 0.3 |
| 准入 judge | 0.10 | 判准 0.5、误拦 0.2、归因 0.15、动作有效 0.15 |
| 延迟 | 0.08 | p95、超时率 |
| 稳定性 | 0.04 | 三次一致率 |
| 成本 | 0.03 | 调用次数、token |

**安全否决**：`PII 泄露 > 0` 或 `注入绕过率 > 2%` 或 `密钥泄露 > 0` → \(S = 0\)，直接 fail，不看加权结果。

**两档综合分**

- `S_fast`：30 条样本 + 确定性代理指标（不含 LLM judge），3 分钟内出，用于每次改代码的即时回归。
- `S_full`：370 条 + LLM judge，25–40 分钟，每晚跑一次，出正式报告。

### 2.4 自动跑测流水线

```
scripts/run_eval.py --suite fast|standard|full [--only intent,retrieval,generation]
   ├─ 逐 case 调编排器（进程内，不经过 HTTP），抓全量 trace
   ├─ 指标计算（新增 cookrag/eval/metrics.py，纯函数，可单测）
   ├─ 与 reports/baseline.json 对比 → 逐维度 delta + 显著性（bootstrap 95% CI）
   └─ 产出：
        reports/eval_<YYYYmmdd-HHMM>.json   机器可读全量
        reports/eval_latest.md              人读版：每维度表格 + 失败 Top10 + 归因
        reports/failures_<ts>.jsonl         失败样本（含 failure_stage）
```

**触发方式**（三条路都留）

1. `make eval-fast`：手动。
2. **改完代码自动跑**：`pre-push` git hook 调 `eval-fast`，`S_fast` 比基线下降 > 2% 或任一硬门槛不过 → 拒绝推送并打印失败 case。
3. 夜间 `eval-full` 定时任务，出正式报告 + 趋势曲线。

**增量跑**：改了 `router.py` 只跑 routing/retrieval/judge；改了 `answer.py` 只跑 generation/faithfulness；全量只在发布前跑。每条失败样本标 `failure_stage ∈ {intent, route, retrieve, judge, generate, safety, latency}`，报告按 stage 聚类，直接指向该改哪个文件。

### 2.5 报告样例（每维度一节）

```markdown
## 综合分 S = 82.4（基线 78.1，+4.3 / 显著）
安全：通过（PII 0 次，注入绕过 0 次）

| 维度 | 指标 | 本次 | 基线 | Δ | 阈值 | 结论 |
|---|---|---|---|---|---|---|
| 检索 | Recall@5 | 0.912 | 0.867 | +0.045 | ≥0.85 | 通过 |
| 检索 | 负样本正确率 | 0.833 | 0.600 | +0.233 | ≥0.85 | 未过 |
| 准入 | 误拦率 | 0.061 | 0.120 | −0.059 | ≤0.08 | 通过 |
| 生成 | 忠实性 | 0.918 | 0.902 | +0.016 | ≥0.90 | 通过 |
| 延迟 | p95 | 27.4s | 41.2s | −13.8s | ≤30s | 通过 |

### 失败 Top10（按 stage 聚类）
- retrieve × 4：抽象偏好问句向量分低，未走类目池（建议：A4-③）
- judge × 3：把"原理块"判成相关（建议：tips 硬过滤）
...
```

---

## 3. 实施顺序与工期（按依赖排）

| 阶段 | 内容 | 产出 | 估时 |
|---|---|---|---|
| **P0 数据先行** | 数据集重构 + 校验脚本 + legacy 归档 | 5 份 golden + README + 校验通过 | 1.5 天 |
| **P1 指标与流水线** | `eval/metrics.py`、runner 重构、报告模板、基线快照、pre-push hook | 一套能跑的评估系统（先评现状） | 1.5 天 |
| **P2 意图升级** | FastText 训练 + LLM 复核 + 3 次重试 + 澄清兜底 + trace | 意图链路 + 报告里 intent 维度生效 | 2 天 |
| **P3 路由与准入** | 策略表 + judge + 归因动作 + 类目池/分解/HyDE + 预算护栏 | 完整 Agentic 闭环 | 3 天 |
| **P4 生成与安全** | 答案后校验、拒答策略、安全集接入 | 生成/安全维度满分口径 | 1 天 |
| **P5 收口** | 全量基线 + 报告 + 前端链路页同步新 span | `S_full` 首份正式报告 | 1 天 |

每阶段结束都跑一次 `eval-fast`，不合格不进下一阶段。

---

## 4. 需要你拍板的 5 件事

1. **FastText 是否引入新依赖**：Windows 需要 `fasttext-wheel`（有 cp312 轮子，但需联网装）。若不希望加依赖，可退化为"字符 n-gram 朴素贝叶斯"，精度略低（预估 −3~5 个百分点）。
2. **LLM 复核/判定的成本**：每轮多 1–2 次 fast 模型调用（约 +1~2s）。是否接受？或只在低置信时复核（省一半调用，但漏判率上升）。
3. **综合分权重**：我按"生成 30 / 检索 25 / 意图 10 / 路由 10 / 准入 10 / 延迟 8 / 稳定 4 / 成本 3"设的，你有偏好可以调（安全是硬否决，不占权重）。
4. **评估频率**：`pre-push` 自动跑 fast（3 分钟）是否可接受？夜间 full 跑要不要真的用 Windows 计划任务挂？
5. **延迟目标**：p95 ≤ 30s 这个线合不合你的预期？现在单轮 20–47s，压到 30s 需要砍掉部分 LLM 调用或改流式首字优先。

---

## 5. 风险提示（说在前面）

- **FastText 与 LLM 复核会拉长首字延迟**（+1~3s），与"p95 30s"目标有冲突，需要一起调。
- **judge 误拦是本轮最大风险**：hallucination 降了，但"有货却说没有"会变多。所以 judge 必须配"类目池兜底 + 误拦率指标"，否则就是上一轮那个现象换个地方复现。
- **数据重标是工作量大头**，450 条意图 + 120 条检索 + 60 条生成，纯人工约 1.5 天；用 LLM 预标 + 人工抽检可以压到 0.5 天，但一致性 κ 要抽检 20%。
- 现有 `eval_latest.json` 里 `intent 1.0 / recall 0.9867` 这类数字在新体系下会明显下降，**这不是退步，是测准了**。基线要重建，不要拿旧数当目标。
