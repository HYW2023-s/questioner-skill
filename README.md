<div align="center">

# Questioner — 一句话，出一整套题

<img src="assets/readme-illustrations/hero.png" width="720" alt="一句话，出一整套题">

**对 AI 说一句话，几十秒后拿到一整套带答案、带解析、分好难度的题目。任意学科。**

遵循 Agent Skills 标准 · 可在 Claude Code / Codex / Cursor 等任意 skills-compatible runtime 使用

</div>

---

## 这是什么

Questioner 是一个自动出题的 Agent Skill。你不用写 prompt、不用手动挑题型，只要像跟人说话一样告诉它：

> 「出 5 道初中难度的机器学习单选题」
> 「根据这份教材 PDF 出一套题」
> 「把这个旧题库翻新一遍」

它就会帮你产出**成套**的题目——不是随手几道，而是覆盖多种题型、分好难度、每道都带标准答案和解析。

和「让 ChatGPT 出几道题」的区别在于：普通 AI 出题是一次性的、题型单一、没人把关质量；Questioner 背后是一个**分工协作的出题团队**，有规划、有出题、有审核、有评判。

## 它好在哪

### 👥 一个出题团队，不是一次问答

<div align="center">
<img src="assets/readme-illustrations/team.png" width="680" alt="多 Agent 协作流水线">
</div>

出题被拆成一条流水线：**规划**（定题型、难度、数量）→ **出题** → **审核**（不合格的自动回炉重做）→ **评判**（校准难度、打标签）。每个环节由专门的 Agent 负责，题目一站站被打磨，而不是一次生成就交差。

### 📚 任意学科都能出

<div align="center">
<img src="assets/readme-illustrations/subjects.png" width="680" alt="任意学科自适应">
</div>

同一套引擎，喂什么学科出什么学科的题。数学、生物、历史、编程、语文……它会先判断学科，再用该学科的知识和思维方式出题，**不会把生物题硬塞进 AI 概念**。人工智能、数学、开源硬件三个方向做了深度调优，其余学科靠 LLM 通用能力自适应。

### 📦 拿到就能用的成套输出

每次出题同时产出两份文件：结构化的 **JSON**（可导入其他系统）和可读的 **Markdown**（题干、选项、答案、解析一目了然）。

## 效果长这样

你说：

```
出 3 道关于光合作用的题目，高中生物难度
```

拿到（Markdown 节选）：

```markdown
## 第 2 题 — 判断题（高中）

题干：在光合作用中，光反应必须在有光的条件下进行，
      而暗反应只能在黑暗条件下进行。

答案：False

解析：暗反应（卡尔文循环）虽然不直接依赖光照，但需要光反应
      提供的 ATP 和 NADPH。有光照时光反应持续进行，暗反应也
      能同时进行，并非只在黑暗条件下发生。
```

## 快速开始

**1. 安装**

```bash
git clone https://github.com/HYW2023-s/questioner-skill.git
cd questioner-skill
pip install langgraph                    # 处理 PDF/DOCX 再装 pdfplumber python-docx

# 软链到你的 runtime 的 skills 目录
#   Claude Code: ~/.claude/skills/   Codex: ~/.codex/skills/   Cursor: ~/.cursor/skills/
ln -sf "$(pwd)/questioner-skill" <你的 skills 目录>/questioner
```

**2. 填一个 API Key**

```bash
mkdir -p ~/.claude/questioner
cp questioner-skill/scripts/config_template.json ~/.claude/questioner/config.json
# 编辑该文件，填入 deepseek_api_key（获取：platform.deepseek.com/api_keys）
```

**3. 直接说话**

在你的 agent 对话里说「出 5 道关于机器学习的单选题，初中难度」即可。结果保存在 `output/` 目录（JSON + Markdown）。

> 只填一个 API Key 就能跑。MySQL 是可选的——不配就走文件输出，配了才启用跨题目去重。

## 五种出题场景

| 你的情况 | 用法 | 一句话 |
|---------|------|--------|
| 有教材 PDF/DOCX，想按章节出题 | 教材出题 | 「根据这份教材出题」 |
| 知道要考哪些知识点 | 知识点出题 | 「出一套关于 XX 的题」 |
| 有旧题库想翻新 | 题库改写 | 「把这个题库改写一遍」 |
| 题目被评委打回要修 | 驳回改造 | 「根据反馈修改这些题」 |
| 要开放性思辨问答 | 哲学思辨 | 「出一套思辨讨论题」 |

## 配置项

| 字段 | 必填 | 说明 |
|------|------|------|
| `deepseek_api_key` | ✅ | 出题用的模型 Key |
| `bailian_api_key` | | 备用模型（阿里百炼） |
| `generation_model` / `evaluation_model` | | 出题 / 评审模型，有默认值 |
| `mysql_*` | | 全部留空 = 纯文件输出；配置后启用去重 |
| `output_dir` | | 输出目录，默认 `./output` |

<details>
<summary><b>进阶：内部是怎么跑的</b>（点击展开）</summary>

<br>

引擎基于 **LangGraph** 编排多个 Agent 协作，核心设计：

- **确定性路由**：Agent 之间的流转由一个纯规则的状态机（`_sub_router`）决定，不靠 LLM 判断路由，避免"模型幻觉路由"；`max_rounds` 硬上限防止死循环。
- **状态驱动 + 幂等合并**：`QuestionerState` 贯穿全流程，自定义 reducer（`ided_add`）按 ID 幂等合并，多个 generator 并发写入不重复、不遗漏。
- **规则兜底**：规划类 Agent 的 LLM 输出解析失败时走规则 fallback，不阻塞流程。

五条管线对应五种场景：

| 管线 | 模式 | 架构 |
|------|------|------|
| 教材出题 | `textbook` | LangGraph 全自动 |
| 知识点出题 | `knowledge` | LangGraph（最常用） |
| 题库改写 | `rewrite` | Python 直连，20 并发 |
| 驳回改造 | `reject` | Python 直连，逐题改造 |
| 哲学思辨 | `philosophy` | Python 直连，三必查审核 |

出题标准：每知识点 45 题（单选 10 + 多选 8 + 判断 10 + 填空 8 + 配对 3 + 仿真 3 + 问答 3），难度分小学 / 初中 / 高中三级。用 `--count N` 可按比例缩放到指定题数。

更多细节见 [references/pipeline_modes.md](references/pipeline_modes.md)。

</details>

---

<div align="center">
<sub>配图由 Ian「小黑」手绘风格生成 · 引擎基于 LangGraph 多 Agent 协作</sub>
</div>
