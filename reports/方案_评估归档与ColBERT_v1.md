# 方案：评估报告归档 + 自动跑测 + ColBERT 检索通道（v1）

日期：2026-12-15　状态：待批准　适用项目：`E:\项目二\cook-rag`

本轮包含三件事，按依赖顺序执行：

- Phase 1　评估报告规范化归档 + 改后端代码自动跑评估（先做，后面两个阶段都靠它出证据）
- Phase 2　ColBERT 向量与检索通道 + 意图→通道矩阵（含成本控制）
- Phase 3　此前已批准的 `meta_explain`（解释上一轮推荐理由）——放在最后，因为它要复用 Phase 1 的报告来验证

---

## Phase 1　评估报告归档与自动跑测

### 1.1 现在的问题

`reports/` 目录当前状态：`eval_latest.md` / `eval_latest.json` 每次被覆盖，历史只剩 17 个 `eval_20261214-162936.json` 这种裸时间戳文件，没有套件名、没有综合分、没有改动来源，翻起来对不上号；`eval_watch.log` 里的记录也只有一行尾输出。等于「跑过，但无法复盘」。

### 1.2 目录与命名

```
reports/
├── runs/                                  # 所有跑测归档，一个 run 一个文件夹
│   ├── index.md                           # 人读索引表（按编号倒序）
│   ├── index.json                         # 机器读索引（脚本/看板用）
│   ├── .seq                               # 自增序号（原子写，防并发重号）
│   ├── R0001_2026-12-15_1032_fast/
│   │   ├── eval.md                        # 报告正文（与现在 eval_latest.md 同结构）
│   │   ├── eval.json                      # 原始指标
│   │   └── meta.json                      # 元数据：编号/时间/套件/耗时/触发原因/改动文件/环境
│   └── R0002_2026-12-15_1108_standard/
│       └── ...
├── eval_latest.md                         # 保留：始终等于最近一次的 eval.md（兼容现有习惯）
├── eval_latest.json
├── baseline.json                          # 按套件存的基线（已实现）
└── legacy/                                # 旧的裸时间戳报告，原样迁入，不再新增
```

命名规则：`R{4 位序号}_{YYYY-MM-DD}_{HHMM}_{套件}`

- 序号全局单调递增，从 `R0001` 开始，与套件无关；补零到 4 位，将来上千次也不用改名。
- 时间取本地时区（JST，UTC+9），精确到分钟；同一分钟内重复触发靠序号区分。
- 套件写进文件夹名，`fast` / `standard` / `full` 一眼可分。
- 文件夹内固定三个文件，文件名不带时间戳，路径稳定，方便脚本引用。

`meta.json` 字段：

| 字段 | 含义 |
|---|---|
| `run_id` / `seq` | `R0007` / `7` |
| `started_at` / `finished_at` / `duration_s` | 起止与耗时 |
| `suite` | fast / standard / full |
| `tag` | 人为标注，如「colbert 通道上线」 |
| `trigger` | `manual` / `watch` / `hook` |
| `changed_files` | 触发本次跑的改动文件（watch 模式自动填） |
| `git_commit` / `git_dirty` | 提交号与是否有未提交改动（非 git 仓库时留空） |
| `composite` / `scores` / `delta` / `gate` | 综合分、维度分、与基线差、门禁结果（passed/failed/blocked） |
| `env` | `offline_mode`、模型名、检索配置摘要（通道开关与权重） |

`index.md` 一行一个 run：

| 编号 | 时间 | 套件 | 综合分 | Δ基线 | 门禁 | 耗时 | 触发 | 备注 |
|---|---|---|---|---|---|---|---|---|
| R0007 | 12-15 10:32 | standard | 91.19 | +0.9 | 通过 | 24m10s | watch | colbert 通道上线 |

### 1.3 自动触发

`scripts/watch_eval.py` 升级（保留现有 CLI，行为增强）：

1. **监听范围**：`src/cookrag/**/*.py`（后端逻辑，主触发）、`config/**/*.yaml`（检索/模型配置）。`scripts/`、`web/`、`data/` 默认不触发（改文档和前端不该跑后端评估），需要时用 `--all` 打开。
2. **静默合并**：改动后静默 `--debounce 4` 秒再跑，连续保存合并成一次。
3. **串行不并发**：跑的过程中再有改动，只记一个「待跑」标记，本轮结束后立即补跑一次，不并行占 CPU（bge-m3 + reranker 已经很吃 CPU）。
4. **跑前记录改动清单**：写入本次 `meta.json.changed_files`，报告里能直接看到「这次是因为改了哪几个文件」。
5. **跑完落 archive**：调用 `scripts/run_eval.py`，统一走归档逻辑；控制台打印一行 `R0007 standard S=91.19 (+0.9) 通过 24m10s → reports/runs/R0007_.../eval.md`。
6. **门禁不静默**：`Δ < -2` 或安全门槛失败 → `meta.json.gate = failed`，index 行标红（`**失败**`），控制台打醒目提示；但**不自动回滚代码**，是否回退由你定。

补充入口：

- 手动跑：`python scripts/run_eval.py --suite standard --tag "colbert 上线"`，同样产出 `Rxxxx`。
- 可选 hooks：`scripts/eval_hook.py` 供 git `pre-push` 调用（跑 fast，失败阻止推送）。默认不装，避免拖慢日常提交。

### 1.4 代码落点

| 文件 | 改动 |
|---|---|
| `src/cookrag/eval/archive.py`（新增） | 序号分配、目录创建、meta 组装、index.md/json 重写、latest 同步 |
| `src/cookrag/eval/report.py` | `save()` 改为只负责渲染，不再决定落盘路径 |
| `scripts/run_eval.py` | 新增 `--tag` / `--trigger` / `--no-archive`；跑完调用 archive |
| `scripts/watch_eval.py` | 监听范围收窄到后端逻辑、合并改动、串行补跑、传 changed_files |
| `reports/legacy/` | 一次性把 17 个旧 `eval_*.json` 迁进来 |
| `使用说明.md` + `reports/指标口径.md` | 补「报告在哪、怎么读、怎么复跑」 |

### 1.5 验收标准

- 改一个 `src/cookrag/**` 下的 `.py` 并保存，5 分钟内自动出现新的 `Rxxxx_.../{eval.md,eval.json,meta.json}`，`index.md` 多一行，`eval_latest.md` 同步更新。
- 连续保存 3 次只跑 1 次（合并生效）；跑的过程再改，结束时补跑且不重号。
- 把 `reports/baseline.json` 里 standard 的分数手动抬高 5 分再跑，`gate` 必须变 `failed` 且 console 有明显提示。

---

## Phase 2　ColBERT 向量与检索通道

### 2.1 先说结论：用哪种 ColBERT

严格意义的 ColBERT 是「文档按 token 存多向量，查询也按 token 编码，用 MaxSim 做晚交互」。落地有两条路：

| 方案 | 做法 | 中文效果 | 依赖/成本 | 结论 |
|---|---|---|---|---|
| A. 官方 ColBERTv2 权重（`colbert-ir/colbertv2.0`） | 下载 BERT-base 多向量模型 + PLAID 索引 | **差**（英文语料训练，中文按字切分后语义几乎失效） | 新模型 ~440MB + ragatouille/PLAID 依赖 | 不采用 |
| B. **bge-m3 编码器 token 向量 + MaxSim**（推荐） | 复用已在跑的中文模型，取最后一层 token 级隐状态，投影到 128 维存 fp16，检索时算 MaxSim | 好（bge-m3 是中文强模型） | 零新模型，产物 ~80MB | **采用** |

方案 B 与 ColBERT 的差别只在「编码器权重从哪来」，打分机制完全一致（token 级晚交互 + MaxSim），且不引入新依赖、不新增下载、中文不退化。文档里统一叫「ColBERT 通道（bge-m3 晚交互）」，不冒充论文复现。

### 2.2 索引设计（一次性）

- 输入：现有 `data/processed/chunks.jsonl`，**2962 个 chunk**（393 道菜）。
- 编码：bge-m3 取 token 级输出 → 去掉 `[CLS]/[SEP]` → 每 chunk 截断到 ≤180 token → 固定随机正交投影（128 维，种子固定，可复现）→ fp16。
- 产物：`data/index/colbert/chunks.npz`（token 向量 + 偏移表 + chunk_id）、`data/index/colbert/meta.json`（模型名、维度、截断长度、投影种子、构建时间）。预计 **60–90MB**，内存 mmap 加载。
- 构建耗时：**实测修正**——CPU（14 线程，torch 2.15.0+cpu）单条 chunk 编码约 0.35–0.7 秒，`--batch 16` 后总量仍在 **25–35 分钟**（原先估的 2–3 分钟是按 ~40ms/chunk 算的，实测差一个数量级）。增量模式按 chunk 指纹跳过未变块，日常改语料只增量补。
- 不写 Milvus：Milvus 没有原生晚交互打分，硬塞多向量字段会把一个简单问题复杂化；2962 条规模下内存 npz 更快也更好调试。

### 2.3 检索设计（查询期）

两段式，避免全库暴力 MaxSim：

1. **预筛**：先用现有 vector + keyword 融合取 top-300 chunk（约 30–60ms，本来就要算）。
2. **MaxSim 精排**：只在这 300 条上算 token 级匹配（300 × ~80 token × 查询 ~15 token），CPU 约 **15–30ms**。
3. **并入融合**：ColBERT 分数按通道权重并入 RRF，再交给现有 reranker 取 top5。

- 查询编码一次约 20–40ms（bge-m3 已加载，复用同一进程）。
- **单次检索增量延迟目标 <100ms**；相对现在 p50 数十秒的 LLM 环节可忽略。
- 内存增量 ~80MB（bge-m3 本身约 2GB），可接受；模型不额外加载，无 CPU 抢占问题。
- **LLM token 成本 = 0**：全程本地模型，不调 API。

配置项（`config/retrieval.yaml`）：

```yaml
  - {name: colbert, engine: local_npz, top_k: 300, weight: 1.1, enabled: true,
     max_doc_tokens: 180, dim: 128, fp16: true}
```

`enabled` 支持按意图动态关闭（见 2.4），关闭时零开销。

### 2.4 意图 → 通道矩阵

先明确「复杂问题」的判定（写进 trace，可解释、可测）：

```
复杂分 = 句长>24字(1) + 约束实体≥2个(1) + 对比/多目标词(1) + 需要拆子问题(1) + 意图置信度<0.55(1)
复杂分 ≥ 2 → 复杂
```

约束实体指食材、忌口、用时、人数、口味、难度这六类里被识别出的个数；对比/多目标词指「和/还是/哪个更/分别/同时/既…又/另外/顺便」。

| 意图 | 语义 vector | 关键词 keyword | 图谱 graph | **ColBERT** | 类目池 pool | 设计理由 |
|---|---|---|---|---|---|---|
| 菜谱做法（菜名明确） | ✓ 兜底 | ✓✓ | – | **✓** | – | 菜名 + 主料 + 步骤动词的词级匹配最准 |
| 菜谱做法（菜名模糊/口语） | ✓✓ | ✓ | – | **✓** | – | 同义改写（番茄↔西红柿）靠语义，细节靠晚交互 |
| 推荐（简单：今天吃什么） | ✓✓ | ✓ | – | **✗** | ✓（仅抽象/类目） | 无需词级精度，省一次计算 |
| 推荐（复杂/多约束） | ✓ | ✓ | ✓ | **✓✓** | – | 多重约束下晚交互最能区分「像但不对」的候选 |
| 知识问答（单点原理） | ✓ | ✓✓ | – | **✗** | – | 知识块短，BM25 + 语义已够 |
| 知识问答（对比/多实体） | ✓ | ✓ | ✓ | **✓** | – | 「生抽和老抽区别」这类要逐点比对 |
| 食材替换 | – | ✓✓ | ✓✓ | **✗** | – | 图谱里的替代关系是权威源，词级匹配无用 |
| 份量换算 | – | ✓✓ | ✓ | **✗** | – | 只需定位到那道菜，不做内容匹配 |
| 配餐/一日三餐 | ✓ | ✓ | – | **✗** | ✓✓ | 按类目与营养搭配，不做词级 |
| 解释追问（meta_explain） | – | – | – | **✗** | – | 不检索，读决策快照 |
| 记偏好 / 闲聊 / 超范围 | – | – | – | **✗** | – | 不检索 |

融合权重（RRF 内）：`keyword 1.2 > colbert 1.1 > vector 1.0 > graph 0.8`；复杂句场景把 `colbert` 提到 `1.2`。

### 2.5 成本总账

| 项目 | 一次性 | 每次查询 | 说明 |
|---|---|---|---|
| 模型下载 | 0 | 0 | 复用 bge-m3 |
| 索引构建 | 25–35 分钟 CPU（实测，见 2.2） | – | 增量模式按 chunk 指纹跳过 |
| 磁盘 | 60–90MB | – | npz，可随时删重建 |
| 内存 | +80MB 常驻 | – | mmap，惰性加载 |
| 延迟 | – | +60–100ms | 预筛 + 300 条精排 |
| LLM token | 0 | 0 | 全本地 |
| 维护 | 1 个构建脚本 + 1 个通道 + 1 段配置 | – | 关掉开关即回到现状 |

对比一下：现在单次回答的 LLM 环节 p50 是 50–80 秒，ColBERT 增加的 0.1 秒不到 0.2%；而它能省掉的是「reranker 看到 5 条平庸候选」这种更贵的错误。

### 2.6 与评估的衔接（必须做，否则无法证明有用）

1. `golden_route.jsonl` 增加 20 条「复杂问题」（多约束/对比/长句），`expected` 里带上 `colbert`，让路由准确率能被检验。
2. `golden_retrieval.jsonl` 增加 12–15 条复杂用例（两类：多重约束推荐、含两个实体的对比问答）。
3. 新增一组 A/B：同一份数据集，`colbert.enabled=false` 与 `true` 各跑一次 standard，用 Phase 1 的归档产出 `R00xx` 两份报告，直接看 retrieval 维度、R@5、MRR 与延迟差异。
4. **准入标准**：复杂子集 R@5 提升 ≥3 个百分点，或 MRR 提升 ≥0.02，且 p95 检索延迟增量 <150ms。达不到就保留代码但默认 `enabled: false`，不硬吹收益。

### 2.7 代码落点

| 文件 | 改动 |
|---|---|
| `src/cookrag/retrieval/colbert.py`（新增） | 编码、索引读写、MaxSim 打分 |
| `scripts/build_colbert_index.py`（新增） | 构建/增量重建索引，带 `--rebuild` |
| `src/cookrag/retrieval/pipeline.py` | 新增 colbert 通道调用与融合；预筛复用现有结果 |
| `src/cookrag/agentic/router.py` | 通道矩阵 + 复杂分计算，产出 `colbert` 通道与理由 |
| `src/cookrag/intent/classifier.py` | 约束实体计数（复用 `_extract_entities`） |
| `config/retrieval.yaml` | colbert 通道配置 |
| `web/src/components/TracePage.tsx` | 通道名 `colbert → 词级晚交互`，检索卡片展示预筛条数与精排条数 |
| `data/eval/golden_route.jsonl` / `golden_retrieval.jsonl` | 补复杂用例 |

---

## Phase 3　meta_explain（此前已批准，此处仅列范围）

- 新增意图 `meta_explain`（规则优先：追问锚点 + 决策对象），不送 LLM 复核改判。
- 每轮落「决策快照」（候选、位次、重排分、judge 判定、约束），保留最近 3 轮。
- 解释通路不检索，只用快照事实作答；名字对不上就反问指哪一个；快照缺失就说「上一轮的候选没留」。
- 普通推荐回答末尾加一句「为什么先给你这道」。
- 评估加 `golden_meta.jsonl`（20 条）与四个指标：意图准确率、解释忠实性、指代正确率、误澄清率。

---

## 执行顺序与工期

| 阶段 | 内容 | 预计 | 产出验证 |
|---|---|---|---|
| 1 | 归档 + 自动跑测 | 1.5–2 小时 | 一次真实 watch 触发，产出 R0001 |
| 2 | ColBERT 通道 + 路由矩阵 + 数据集补充 | 4–6 小时 | A/B 两份归档报告，指标对比 |
| 3 | meta_explain + 评估 | 3–4 小时 | 截图里那句话能被正确回答 |

风险与对策：

- **CPU 竞争**：bge-m3 + reranker + colbert 同进程，首次索引会占满 CPU 几分钟——放在你空闲时跑，构建脚本带进度输出。
- **收益不确定**：短 chunk（多数 chunk 只有几十字）上晚交互未必显著强于 BM25 + 语义。所以 2.6 的准入标准是先定好的，达不到就默认关闭，代码保留。
- **序号并发**：`.seq` 用文件锁自增；同时手动跑两次时后者排队而不是覆盖。
- **报告膨胀**：每次 fast 归档约 10KB，一天几十次也就几百 KB；如需清理，保留最近 200 个 run 的自动清理开关（默认关）。