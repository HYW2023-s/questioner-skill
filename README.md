# Questioner Skill — AI 自动出题系统

一个 Claude Code Skill。说句话，它就帮你出题——不限于 AI、数学、编程，**任意学科，一句话出题**。

## 为什么做这个

出题是件费时费力的事。一套覆盖多知识点、多题型、多难度的卷子，人工出至少半天。而普通的"让 ChatGPT 出几道题"又太粗糙——题型单一、难度跑偏、没有质量把关。

Questioner Skill 把一套完整的**多 Agent 协作出题引擎**打包成 Claude Code Skill。它不只是调一次 LLM，而是模拟了一个出题团队的工作流程：有人规划、有人出题、有人审核、有人评判。最后输出结构化的 JSON + 可读的 Markdown。

## 架构

```
用户一句话
  │
  ▼
┌──────────────────────────────────────────────────┐
│              Questioner Skill (入口)               │
│  解析需求 → 检测模式 → 加载配置 → 调用引擎        │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────┐
│          LangGraph 多 Agent 协作引擎               │
│                                                    │
│  ┌──────────────┐    ┌──────────────────┐         │
│  │ team_leader  │───▶│knowledge_splitter│         │
│  │  指挥家       │    │  知识点拆分        │         │
│  │  一次规划     │    │  单知识点快速路径   │         │
│  │  全流程       │    │  + LLM兜底        │         │
│  └──────┬───────┘    └────────┬─────────┘         │
│         │                     │                    │
│         ▼                     ▼                    │
│  ┌──────────────┐    ┌──────────────────┐         │
│  │question_leader│◀──│knowledge_points  │         │
│  │  出题规划     │    │  知识点列表        │         │
│  │  强制45题/kp  │    └──────────────────┘         │
│  │  规则兜底     │                                  │
│  └──────┬───────┘                                  │
│         │                                           │
│         ▼                                           │
│  ┌──────────────────────────────────────┐          │
│  │         sub_router（确定性路由）       │          │
│  │  优先级状态机，非 LLM 调用            │          │
│  │  防死循环：max_rounds 硬上限          │          │
│  └──┬──────────┬──────────┬─────────────┘          │
│     │          │          │                         │
│     ▼          ▼          ▼                         │
│  ┌──────┐ ┌────────┐ ┌───────┐                     │
│  │generator│ │reviewer│ │image  │                    │
│  │ 出题    │ │ 审核    │ │ 配图   │                   │
│  │ 8并发   │ │ 10并发  │ │(暂停)  │                   │
│  │ 20题/批 │ │ 10题/批 │ │       │                    │
│  └──┬───┘ └───┬────┘ └───────┘                     │
│     │         │                                      │
│     └────┬────┘                                      │
│          │ 不通过 → regenerate_hint → 重生成(最多1次)│
│          ▼                                           │
│  ┌──────────────┐    ┌──────────────────┐          │
│  │    judge     │───▶│    storage       │          │
│  │  难度评判    │    │  入库+字段补全    │          │
│  │  标签审查    │    │  幂等去重         │          │
│  └──────────────┘    └──────────────────┘          │
│                                                    │
└────────────────────────────────────────────────────┘
```

### 为什么用 LangGraph

| 特性 | 说明 |
|------|------|
| **状态驱动** | `QuestionerState` TypedDict 贯穿全流程，每个节点读写同一份状态，天然支持并行节点结果合并 |
| **自定义 Reducer** | `ided_add` 按 ID 幂等合并题目列表，多 generator 并发写入不重复 |
| **确定性路由** | `_sub_router` 是纯规则的状态机（非 LLM），不会产生"模型幻觉路由" |
| **防死循环** | `max_rounds` 硬上限，generate ↔ review 循环不会无限跑 |
| **LLM 规则兜底** | `team_leader` 和 `question_leader` 都有规则 fallback，JSON 解析失败不阻塞 |
| **可观测** | `history` 字段记录每一步执行日志，`WorkflowLogger` 输出 JSONL + summary + report |

### 16 个 Agent 各司其职

| Agent | 职责 | 关键能力 |
|-------|------|---------|
| **team_leader** | 指挥家：一次性规划全流程 | LLM 规划 + 规则兜底，输出可并发执行的 Agent 列表 |
| **material_processor** | 教材解析 | PDF/DOCX → 结构化知识点 |
| **knowledge_splitter** | 知识点拆分 | 单知识点快速路径 + LLM 兜底，表格每行一个考点 |
| **question_leader** | 出题规划 | **强制** `kp_count × 45` 题，不受 LLM 不稳定性影响 |
| **generator** | 出题生成 | 8 并发 × 20 题/批，7 种题型各有一个专用生成器 |
| **reviewer** | 质量评审 | 20 并发单题审核，不通过附 `regenerate_hint` 明确修改方向 |
| **judge** | 难度评判 | 5 级认知层次校验 + 知识标签审查 |
| **storage** | 入库 | 幂等去重 + `difficulty_tier` / `knowledge_tag` / `quality_score` 自动补全 |
| **dedup_checker** | 去重 | Embedding（MySQL 持久化）→ 三层漏斗 → LLM 终判 |
| **reject_analyzer** | 驳回分析 | 分析评委反馈，输出改造方向 |
| **reject_rewriter** | 驳回改造 | 根据分析结果逐题改造 |
| **philosophy_generator** | 哲学出题 | 3 并发，小/初/高各 2 题/话题 |
| **philosophy_reviewer** | 哲学审核 | 三必查：辩证空间 + 多角度分析 + AI场景落地 |
| **image_generator** | 配图 | 已全局暂停（API key 已关闭） |
| **pipeline_dedup** | 管线去重 | 入库后自动增量去重 |
| **excel_importer** | Excel 导入 | 竞赛题库批量解析 |

## 五条出题管线

| 管线 | 模式 | 输入 | 处理什么问题 |
|------|------|------|------------|
| **Graph A** 教材出题 | `textbook` | PDF/DOCX 教材 | 老师手上有教材，需要根据章节内容出整套题 |
| **Graph B** 题库改写 | `rewrite` | Excel/Word 竞赛题库 | 旧题库翻新——保留考点和难度，换题干和选项 |
| **Graph C** 知识点出题 | `knowledge` | MD 知识点列表 / 口述主题 | 知道要考什么，直接按知识点出题 |
| **Graph D** 驳回改造 | `reject` | 审核不通过的题目 | 题目被评委打回，根据反馈意见逐题修复 |
| **Graph E** 哲学思辨 | `philosophy` | 哲学话题树 MD | 需要开放性思辨问答，覆盖小学/初中/高中 |

### 各管线内部流程

**Graph A（教材出题）**：
```
PDF/DOCX → 解析知识点 → 拆分为考点 → 每考点 45 题 → LLM 评审
  → 不通过重生成 → 难度评判 → 入库 → 去重
```
全自动 LangGraph 管线。从教材到题目一气呵成。

**Graph B（题库改写）**：
```
Excel/Word 题库 → 解析原题 → 20 并发 LLM 改写 → 批量入库
```
不经过 LangGraph，Python 直连管线。效率最高（4.5x 加速）。

**Graph C（知识点出题）**：
```
知识点列表 → 拆分考点 → 规划（强制 45题/kp）→ 出题 ↔ 评审 → 评判 → 入库 → 去重
```
最常用的模式。用户口述主题即可，无需文件。

**Graph D（驳回改造）**：
```
加载 quality_pass=0 的题 → 分析驳回原因 → 逐题改造 → 新题入库（不删旧题）
```
Python 直连管线。逐题处理，新题入库 quality_pass=1，旧题保留。

**Graph E（哲学思辨）**：
```
话题树 MD → 解析 45 个三级话题 → 3 并发出题（小/初/高各 2 题/话题）
  → 哲学审核（三必查）→ 入库 → 去重
```
总产出：270 题（小 90 + 初 90 + 高 90），四角度轮换（观点/分析/方案/预判）避免雷同。

## 快速开始

### 1. 安装

```bash
# 克隆项目
git clone https://github.com/HYW2023-s/questioner-skill.git
cd questioner-skill

# 安装依赖（PDF/DOCX 处理为可选）
pip install langgraph

# 如处理 PDF/DOCX：
pip install pdfplumber python-docx

# 安装 Skill（软链到你的 agent runtime 的 skills 目录）
# Claude Code: ~/.claude/skills/    Codex: ~/.codex/skills/    Cursor: ~/.cursor/skills/    其他兼容 runtime 见各自文档
ln -sf "$(pwd)/questioner-skill" <你的runtime的skills目录>/questioner
```

> 本 skill 遵循 Agent Skills 标准，可在任何 skills-compatible runtime（Claude Code / Codex / Cursor / OpenClaw 等）中使用；上面的路径按你所用 runtime 替换。

### 2. 配置 API Key

```bash
mkdir -p ~/.claude/questioner
cp questioner-skill/scripts/config_template.json ~/.claude/questioner/config.json
```

编辑 `~/.claude/questioner/config.json`，填入 `deepseek_api_key`。

获取 Key：[platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)

配置项说明：

| 字段 | 必填 | 说明 |
|------|------|------|
| `deepseek_api_key` | ✅ 是 | DeepSeek API Key |
| `bailian_api_key` | 否 | 阿里百炼 API Key（备用模型） |
| `generation_model` | 否 | 出题模型，默认 `deepseek-v4-pro` |
| `evaluation_model` | 否 | 评估模型，默认 `deepseek-chat` |
| `mysql_*` | 否 | MySQL 配置。全部留空 = 输出 JSON 文件 |
| `output_dir` | 否 | 输出目录，默认 `./output` |

### 3. 开始用

在你的 agent 对话里直接说：

```
出 5 道关于机器学习的单选题，初中难度
```

输出文件在 `output/` 目录：

- `questions_{batch_id}.json` — 结构化数据
- `questions_{batch_id}.md` — 可读文档

## 出题能力一览

| 能力 | 详情 |
|------|------|
| 题型 | 单选 10 + 多选 8 + 判断 10 + 填空 8 + 配对 3 + 仿真 3 + 问答 3（每知识点 **45 题**） |
| 难度 | 小学（感知体验）/ 初中（理解应用）/ 高中（设计创造） |
| 学科 | AI、数学×AI、开源硬件已深度调优；其他学科 LLM 自适应 |
| 质量 | 6 维 LLM 自动评审 + 不通过自动重生成 |
| 输出 | JSON（可导入系统） + Markdown（直接可读） |
| 去重 | Embedding 三层漏斗去重（需 MySQL） |

## 与普通 LLM 出题的对比

| 能力 | 普通 LLM | Questioner Skill |
|------|---------|-----------------|
| 单次产出 | 几道~十几道 | 每知识点 45 道，可批量上千 |
| 题型 | 单一 | 7 种自动配比 |
| 质量把关 | 无 | LLM 自动评审 + 不通过重生成 |
| 输出 | 纯文本 | 结构化 JSON + Markdown |
| 学科 | 受 prompt 限制 | 任意学科自适应 |
| 教材 | 需手动提取 | 自动解析 PDF/DOCX |
| 难度 | 模糊 | 小学/初中/高中 3 级精确分层 |
| 去重 | 无 | Embedding 三层漏斗 |
