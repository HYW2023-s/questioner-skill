---
name: questioner
description: "自动出题系统，基于 LangGraph 多 Agent 协作，支持从教材、知识点、竞赛题库生成题目。This skill should be used when the user wants to generate exam questions, create quizzes, or build question banks in any subject. Triggers include: '出题', '生成题目', 'generate questions', 'create quiz', '出试卷', 'make exam', '题库', 'question bank', any subject name + 题 (e.g. '数学题/math questions', '物理题/physics questions', '历史题/history questions'). Supports 5 pipeline modes (textbook/knowledge/rewrite/reject/philosophy) with auto-detection and cross-subject adaptive generation."
---

# 自动出题系统（Questioner Skill）

> 基于 LangGraph 多 Agent 协作的智能出题引擎。支持 7 种题型、5 条管线、任意学科自适应出题。

## 设计概述

本 skill 封装了完整的中小学竞赛出题系统。核心能力：

- **5 条出题管线**：教材解析出题、知识点出题、题库改写、驳回改造、哲学思辨
- **7 种题型**：单选题、多选题、判断题、填空题、配对题、仿真题、问答题
- **学科自适应**：LLM 根据用户输入的学科自动决定出题策略和评审标准（不限于 AI/数学/开源硬件）
- **多 Agent 协作**：指挥家规划 → 出题生成 → 质量评审 → 难度评判 → 自动入库
- **输出格式**：JSON 格式题目数据 + 可读 Markdown 文件（可配置 MySQL 入库）

## 目录结构

```
questioner-skill/
├── README.md                      # 用户文档
├── SKILL.md                       # 本文件 — Skill 定义
├── questioner/                    # 出题引擎（LangGraph 多 Agent 协作）
│   ├── orchestrator.py            # 统一入口 run_pipeline()
│   ├── graphs.py                  # LangGraph 图构建
│   ├── state.py                   # QuestionerState 状态定义
│   ├── llm_client.py              # LLM 客户端（多厂商双路由）
│   ├── agents/                    # 16 个 Agent
│   │   ├── team_leader.py         # 指挥家
│   │   ├── knowledge_splitter.py  # 知识点拆分
│   │   ├── question_leader.py     # 出题规划
│   │   ├── langgraph_generator.py # 出题生成
│   │   ├── quality_reviewer.py    # 质量评审
│   │   ├── question_generators/   # 7 个题型生成器
│   │   └── ...
│   └── config/
│       └── apikey.py              # API Key 统一入口
├── scripts/
│   ├── run_pipeline.py            # 出题入口脚本
│   └── config_template.json       # 配置文件模板
├── references/
│   └── pipeline_modes.md          # 五条管线详细说明（Step 3 模式不确定时加载查阅）
├── assets/
│   └── promotion.html             # 宣传页面（Claude Code 终端风格）
└── test-prompts.json              # 质量验证测试集（Darwin 评分用，非运行时依赖）
```

---

## 🔴 检查点：首次使用前必须完成

在调用任何出题功能之前，确认以下事项：

1. **配置文件已创建**：`~/.claude/questioner/config.json` 存在且包含有效的 API Key
2. **Python 环境可用**：项目根目录的 `questioner/` 可被 Python 导入
3. **依赖已安装**：`pip install langgraph pymysql pdfplumber python-docx`（PDF/DOCX 和 MySQL 为可选依赖）

如果配置文件缺失，跳到"配置文件设置"章节。

---

## 工作流

### Step 1：确认配置

读取 `~/.claude/questioner/config.json`。

**输入**：无
**输出**：配置状态（有效 / 缺失 / 部分缺失）

**如果配置文件不存在**：
→ 将 `scripts/config_template.json` 复制到 `~/.claude/questioner/config.json`
→ 提示用户填入 `deepseek_api_key`（必填）和其他可选配置
→ 🛑 STOP，等待用户填写完成后再继续

**如果 API Key 为空**：
→ 提示用户编辑 `~/.claude/questioner/config.json`，填入 API Key
→ 🛑 STOP

**配置文件格式参考**：见下方"配置文件参考"章节。

### Step 2：理解用户需求

分析用户的输入，提取关键信息：

| 要素 | 提取方式 | 默认值 |
|------|---------|--------|
| 学科/主题 | 从用户输入中提取 | AI/人工智能 |
| 难度级别 | 识别"小学/初中/高中/初级/中级/高级" | 初中 |
| 题目数量 | 识别数字（"5道"、"10个"） | 系统默认（每知识点45题） |

**数量处理规则**：
- 如果用户指定了目标题数（如"5 道"），将此数值作为 `--count` 参数传递给 `run_pipeline.py`（脚本会作为引擎的 `limit` 参数，按比例缩放各题型数量）
- 如果用户未指定数量，系统按每知识点 45 题的标准自动计算
- 每知识点 45 题的拆分：单选 10 + 多选 8 + 判断 10 + 填空 8 + 配对 3 + 仿真 3 + 问答 3
| 题型偏好 | 识别"选择题/判断题/填空题"等 | 全部7种题型 |
| 输入文件 | 识别文件路径（.pdf/.docx/.md/.txt） | 无 |

**输入**：用户的自然语言请求
**输出**：结构化的出题需求（学科、难度、数量、文件）

**如果用户没有指定学科**：
→ 默认按照 AI/人工智能 出题，但告知用户可指定任意学科

**如果用户指定了陌生学科**：
→ 不需要预定义知识库，LLM 会根据学科名称自动生成合适的知识点和题目内容

### Step 3：检测出题模式

根据用户输入和文件类型，自动判定使用哪条管线：

| 条件 | 模式 | 管线 |
|------|------|------|
| 文件包含"教材"、"课本"、"章节" | `textbook` | Graph A — 解析教材 PDF/DOCX → 提取知识点 → 出题 |
| 文件是竞赛题库（含大量"答案:"标记） | `rewrite` | Graph B — 题库改造（LLM 改写+保留考点） |
| 文件是 Markdown 知识点列表 | `knowledge` | Graph C — 知识点 → 出题规划 → 出题 |
| 用户提到"驳回"、"修改题目" | `reject` | Graph D — 驳回题分析→改造 |
| 用户提到"哲学"、"思辨" | `philosophy` | Graph E — 话题树 → 思辨问答 |
| 无文件，纯文本描述主题 | `knowledge` | Graph C — 主题直接出题 |

**输入**：用户需求和文件列表
**输出**：选定的管线模式

**如果自动检测不确定**：
→ 输出以下选项让用户选择：
  ```
  无法自动判断出题模式，请选择：
  1. 教材出题 — 你有 PDF/DOCX 教材文件需要解析出题
  2. 知识点出题 — 你已知要考的知识点或主题
  3. 题库改写 — 你有现成的题库需要改造
  4. 哲学思辨 — 你需要开放性思辨问答
  ```
→ 🛑 STOP，等待用户输入数字 1-4 后再继续，不自动回退

### Step 4：执行出题

🔴 **检查点 — 大批量出题确认**：如果计划出题数超过 100 道，先告知用户预计耗时（约 3-5 秒/题）和 LLM token 消耗，🛑 STOP 等待用户确认后再执行。

调用 `scripts/run_pipeline.py` 执行出题管线。

```bash
python scripts/run_pipeline.py \
  --request "用户需求描述" \
  --mode "auto|textbook|knowledge|rewrite|reject|philosophy" \
  --files "文件1.pdf" "文件2.md" \
  --subject "学科名称" \
  --count 45
```

**输入**：模式、需求文本、文件列表、学科、题数
**输出**：JSON 题目数据 + Markdown 文件

**执行流程**：
1. 脚本加载配置文件 → 设置环境变量
2. 添加 `questioner/` 到 Python path
3. 调用 `orchestrator.run_pipeline()` 执行出题
4. 结果输出到 `questioner/output/` 目录（JSON + Markdown）

**如果 Python 环境缺失**：
→ 提示安装依赖：`pip install langgraph pymysql pdfplumber python-docx`
→ 如果只是出纯文本主题的题目，PDF/DOCX 依赖不是必须的

**如果 API 调用失败**：
→ 检查 API Key 是否有效
→ 检查网络连接
→ 重试最多 3 次（指数退避）
→ 如果仍失败，输出已生成的部分结果

**如果 LLM 返回空响应**：
→ 引擎自动处理：deepseek-v4-pro 是推理模型，推理 token 计入 max_tokens，
  空响应且 finish_reason=length 时自动把 max_tokens 翻倍重试（最多 5 次，上限 16384）
→ 无需人工干预，重试可恢复

### Step 5：输出结果

出题完成后，向用户呈现结果：

1. **统计摘要**：模式、生成题数、通过审核数、耗时
2. **文件路径**：JSON 文件路径 + Markdown 文件路径
3. **题目预览**：展示前 3-5 道题作为样例
4. **后续操作指引**：告知用户以下选项：
   - 调整参数：`python scripts/run_pipeline.py --request "..." --count 20`
   - 补充出题：指定题型 `--mode knowledge` 并限制题型
   - 格式转换：JSON 已保存，可导入其他系统

**输入**：出题结果
**输出**：格式化的结果摘要 + 文件路径

---

## 五条管线详解

> 详细说明见 [references/pipeline_modes.md](references/pipeline_modes.md)

### Graph A — 教材出题（textbook）

解析教材 PDF/DOCX → 提取知识点 → 自动拆分为可出题的考点 → 每考点出 45 题 → 审核 → 入库。

适用场景：用户上传教材文件，需要根据教材内容出题。

### Graph B — 题库改写（rewrite）

读取已有题库 → LLM 改写题干和选项（保留考点和答案）→ 批量入库。

适用场景：用户有现成的竞赛题库（Excel/Word），需要改造为新题。

### Graph C — 知识点出题（knowledge）

从知识点列表（Markdown 文件或用户口述主题）直接出题。每知识点 45 题，覆盖 7 种题型。

适用场景：用户知道要考什么知识点，直接出题。

### Graph D — 驳回改造（reject）

读取审核不通过的题目 → 分析驳回原因 → LLM 改造 → 入库新题。

适用场景：已有题库经过人工审核后，需要修复不通过的题目。

### Graph E — 哲学思辨（philosophy）

从哲学话题树出发 → 生成思辨问答（小/初/高各 2 题/话题）→ 哲学审核（必查辩证空间+多角度+AI场景）→ 入库。

适用场景：需要哲学思辨类开放性问题。

---

## 学科自适应机制

本系统不限定学科。当用户指定一个学科/主题时，LLM 自动完成以下适配：

1. **知识点提取**：根据学科名称生成合适的知识点树
2. **出题策略**：自动判断适合该学科的题型权重（如数学多出计算填空、历史多出判断选择）
3. **难度分层**：自动匹配小学/初中/高中的难度标准
4. **评审标准**：根据学科特点调整质量评审维度（如数学检查答案正确性、历史检查史实准确性）

**已内置优化的学科**（有专门的 prompt 调优）：人工智能、数学×AI、开源硬件
**其他学科**（如物理/化学/生物/历史/地理等）：LLM 通用能力覆盖，出题质量取决于 LLM 对学科的理解程度
**输出提示**：非内置学科完成后自动告知"{{subject}} 非内置优化学科，出题质量取决于 LLM 通用能力，需用户审核"

---

## 配置文件参考

配置文件路径：`~/.claude/questioner/config.json`

```json
{
  "deepseek_api_key": "sk-xxx",
  "bailian_api_key": "",
  "generation_model": "deepseek-v4-pro",
  "evaluation_model": "deepseek-chat",
  "mysql_host": "localhost",
  "mysql_port": 3306,
  "mysql_user": "root",
  "mysql_password": "",
  "mysql_database": "questioner",
  "output_dir": "./output"
}
```

| 字段 | 必填 | 说明 |
|------|------|------|
| `deepseek_api_key` | ✅ 是 | DeepSeek API Key（出题模型） |
| `bailian_api_key` | 否 | 阿里百炼 API Key（备选模型） |
| `generation_model` | 否 | 出题模型（默认 `deepseek-v4-pro`） |
| `evaluation_model` | 否 | 评估/审核模型（默认 `deepseek-chat`） |
| `mysql_*` | 否 | MySQL 配置。全部留空 = 输出 JSON 文件模式 |
| `output_dir` | 否 | 输出目录（默认项目目录下的 `output/`） |

**环境变量优先级**：环境变量 `DEEPSEEK_API_KEY` 会覆盖配置文件中的值。配置文件优先于硬编码默认值。

---

## 反例与黑名单 — 不允许做的事情

本 skill 明确禁止以下行为：

1. **不要在没有配置文件时运行出题**：必须先确认 `config.json` 存在且 API Key 有效
2. **不要修改 questioner/ 源码**：skill 是包装层，所有自定义逻辑在 `scripts/` 中实现
3. **不要硬编码 API Key**：在 skill 的任何文件中嵌入 API Key
4. **不要跳过模式检测**：直接调用 `run_pipeline` 而不判断用户意图对应的模式
5. **不要假设计算机已安装 MySQL**：默认使用 JSON 文件输出模式，除非用户明确配置了 MySQL
6. **不要对非 AI 学科使用 AI 评审标准**：当用户出历史/地理等题目时，不用"AI 素养框架"去评审
7. **不要声称支持所有学科的高质量出题**：明确告知用户，非内置学科（非 AI/数学/开源硬件）的出题质量取决于 LLM 通用能力，用户需自行审核
8. **不要在用户未确认数量时大批量出题**：如果出题数超过 100 道，先告知用户预计的时间和 token 消耗

---

## 失败模式与回退路径

| 触发条件 | 第一线修复 | 仍失败时的回退 |
|---------|-----------|-------------|
| 配置文件缺失 | 复制 `scripts/config_template.json` 到 `~/.claude/questioner/config.json` → 提示用户填入 `deepseek_api_key` → 🛑 STOP，等用户确认"已配置"后重新执行 Step 1 | 使用环境变量 `DEEPSEEK_API_KEY`（如果已设置） |
| API Key 无效 | 提示检查 Key 是否正确 → 提示获取地址 https://platform.deepseek.com/api_keys → 🛑 STOP，等用户更新配置后重新执行 Step 1 | 尝试 `bailian_api_key`（如果已配置） |
| Python 环境缺失 | `pip install langgraph pymysql` | 降级为纯文本提示，不执行代码 |
| LLM 空响应 | 引擎自动翻倍 max_tokens 重试（推理模型 token 预算问题），最多 5 次 | 返回部分结果，标注失败的题目 |
| JSON 解析失败 | 正则提取 + LLM 修复，最多 3 次 | 跳过该题，记录原因 |
| MySQL 连接失败 | 检查配置 → 回退到文件输出模式 | 输出 JSON + Markdown |
| PDF 解析失败 | 尝试 pdfplumber，不行换 pymupdf | 提示用户转换格式后重试 |
| 单题审核不通过 | 附带 regenerate_hint 重生成，1 次 | 保留原始不通过版本 + 标注 |
| 网络超时 | 指数退避重试（2^attempt 秒） | 最多 5 次，然后报错退出 |

---

## 使用示例

### 示例 1：知识点出题

```
用户："帮我出 5 道关于机器学习的单选题，难度初中级别"

执行流程：
  检测模式 → knowledge（无文件，纯主题描述）
  提取知识点 → "机器学习基础"
  出题 → 5 道单选（初中难度）
  输出 → JSON + Markdown
```

### 示例 2：教材出题

```
用户："根据这个教材 PDF 出题：../人工智能基础.pdf"

执行流程：
  检测模式 → textbook（PDF 文件）
  解析 PDF → 提取知识点树
  拆分知识点 → 每个可出题的考点
  出题 → 每考点 45 题
  输出 → JSON + Markdown
```

### 示例 3：自定义学科

```
用户："出 3 道关于光合作用的判断题，高中生物难度"

执行流程：
  检测模式 → knowledge
  学科适配 → "生物/光合作用"（非内置学科，LLM 自适应）
  出题 → 3 道判断题（高中难度）
  输出 → JSON + Markdown
  提示 → "{{subject}} 非内置优化学科，出题质量取决于 LLM 通用能力，需用户审核"
```

### 示例 4：题库改写

```
用户："把这个竞赛题库改写成新题：../历年竞赛题.xlsx"

执行流程：
  检测模式 → rewrite（文件含大量"答案:"标记）
  解析 Excel → 提取原题
  改写 → 逐题 LLM 改写（20 并发）
  入库 → 新题入库
  输出去重结果
```
