"""驳回题目小学改造编排器：逐题改造 → 质量评估 → 入库。

这是专用于"驳回题目→小学改造"场景的确定性编排器，不复用 LangGraph 指挥家。
直接调 6 个 generator + quality_reviewer + storage，路径极简。
"""

import json
import uuid
from llm_client import chat
from config.settings import MAX_RETRY_COUNT

TYPE_DISPLAY = {
    "single_choice": "单选题", "multi_choice": "多选题", "fill_blank": "填空题",
    "true_false": "判断题", "matching": "连线题", "simulation": "仿真题",
}

DIFF_DISPLAY = {"primary": "小学", "junior": "初中", "senior": "高中"}


# ============================================================
#  出题规范（先学习，再出题）
# ============================================================

PRIMARY_EXAMPLES = """## 广州市小学AI素养测试题范例（5-6年级）

以下题目来自官方测试卷，请仔细学习其题干风格、场景选择和难度把控：

=== 单选题范例 ===
1. 在学校智慧教室，小明对着讲台的智能麦克风说"打开投影仪"，设备随即启动。这主要应用了人工智能技术中的（ ）。
   A. 声纹识别  B. 语音识别  C. 图像识别  D. 手势识别
   → 答案: B。特点：校园场景 + "小明"做主语 + 生活化AI应用

2. 学校"AI创客空间"的分拣机器人能识别不同颜色的积木块并放入对应盒子，这主要利用了（ ）技术。
   A. 语音合成  B. 机器学习  C. 机器视觉  D. 虚拟现实
   → 答案: C。特点：动手场景 + 直观的AI技术应用

3. 虽然无人驾驶汽车很智能，但在暴雨天气、道路标识不清的情况下，它可能无法安全行驶。这主要说明了人工智能的什么特点（ ）？
   A. 人工智能在任何情况下都比人聪明  B. 人工智能的能力有局限性  C. 无人驾驶技术已经完美  D. 人工智能会故意犯错
   → 答案: B。特点：通过具体情境让学生理解AI的局限性

4. 新闻APP总是推荐你爱看的体育新闻，而同桌可能被推荐一部你没看过的科幻纪录片。这主要说明（ ）。
   A. 机器推荐绝对客观准确  B. 人的推荐可能更富创造性  C. 人和机器的推荐方式没有区别  D. 机器推荐的效率永远高于人
   → 答案: B。特点：对比人机差异 + 引发思考

5. 阿尔法围棋（AlphaGo）通过学习海量棋谱和自我对弈不断提升棋艺，其核心基础是（ ）。
   A. 拥有超快的单一CPU  B. 运用了大数据和深度学习  C. 程序员在背后实时操控  D. 使用了特殊的编程语言
   → 答案: B。特点：知名AI事件 + 通俗化解释核心技术

=== 判断题范例 ===
6. 人工智能就是研究如何让机器模仿、延伸和扩展人类智能的科学与技术。（√）
7. 物联网是互联网的一部分，它让冰箱、空调等普通电器也能接入网络，变得智能。（√）
8. 扫地机器人如果只是按照事先设定的路线清扫，而不会根据使用情况不断调整方式，一般不属于具有学习能力的人工智能设备。（√）
9. 使用人脸识别门禁、指纹支付等AI技术时，我们可以随意泄露自己的生物信息。（×）
10. 过度依赖智能翻译软件来学习外语，可能会让我们自己练习听力和口语的机会变少。（√）

=== 小学题目关键特征 ===
- 主语常用"小明/小华/小强"，场景在校园/家庭/日常
- 题干控制在1-2句话，50字以内
- 选项简短（5-15字），干扰项明显但与主题相关
- 知识点：语音识别、图像识别、推荐系统、大数据、AI伦理、物联网
- 不涉及代码/公式/算法名/模型名/专业术语
- 强调"理解"而非"记忆"，通过情境让小学生自然理解概念
"""

OUTPUT_STANDARD = """## 中小学AI竞赛出题规范

### 难度分级标准
- **小学（primary）**：基础概念认知 + 体验式学习。用生活中的例子解释AI是什么、能做什么。
  不使用代码、公式、专业术语。题干场景化（校园/家庭/游戏/动画/宠物）。
- **初中（junior）**：理解基本原理 + 简单应用。可涉及AI工作流程的通俗解释，少量技术概念。
- **高中（senior）**：设计思维 + 创新应用。可涉及算法思想、系统设计、伦理辨析。

### 题型规范
| 题型 | 要求 |
|------|------|
| 单选题 | 4个选项(A/B/C/D)，干扰项需有合理性，题干场景化，题干50字以内 |
| 多选题 | 5个选项(A~E)，2-4个正确答案 |
| 填空题 | 1-2个空，答案唯一确定，用___标记空位 |
| 判断题 | 针对常见AI认知误区出题，正误比例约1:1 |
| 连线题 | 左右各3-5对，唯一配对关系 |
| 仿真题 | 生活场景 + 分步推理，不适合小学的可改为判断/填空题 |

### 质量评估标准（5维，每题满分25分）
1. **科学性（30%）**：概念准确，无知识性错误
2. **AI相关性（25%，一票否决）**：核心必须涉及AI的数据/算法/算力或其衍生概念
3. **适龄性（20%）**：难度匹配目标学段，小学题必须小学生能看懂
4. **思维性（15%）**：考查理解/分析/应用，非单纯记忆
5. **规范性（10%）**：选项设计合理，答案唯一

### 小学题目AI概念范围
图像识别、语音助手、推荐系统、智能机器人、AI绘画、智能音箱、
人脸识别、AI翻译、自动驾驶（通俗版）、AI下棋、AI作曲、智能家居

### 语言风格（务必遵循）
- ✅ "小明拍照时，手机自动框出了人脸，这是用了什么技术？"
- ❌ "卷积神经网络通过多层卷积核提取图像特征实现人脸检测"
- ✅ "电脑怎么能听懂人说话呢？"
- ❌ "语音识别系统基于端到端Transformer声学模型"
"""

# 改造 prompt：先学习规范，再改造题目
REWRITE_PROMPT = """你是中小学AI竞赛出题专家。请先学习以下材料，然后按要求改造题目。

=== 学习材料 1：官方小学AI测试题范例 ===
{primary_examples}

=== 学习材料 2：系统出题规范 ===
{output_standard}

---

以上是学习材料和出题规范，请严格遵循。下面有一道被人工评审驳回的题目，请将其改造为**小学（primary）难度**的新题目。

=== 原题信息 ===
原题型：{type_display}
原难度：{diff_display}
知识点：{subject}
原题干：{stem}
原答案：{answer}
驳回原因：{suggestion}

=== 改造要求 ===
请将此题改造为适合**小学3-6年级学生**的题目，严格遵循上述规范中的：
- 难度分级标准（小学=基础概念+体验）
- 题型规范（{type_display}的格式要求）
- 质量评估标准（科学性、AI相关性、适龄性、思维性、规范性）
- 小学AI概念范围和语言风格

注意：
1. difficulty 字段必须填 "primary"
2. 题干场景化，用小学生熟悉的生活情境
3. 不能出现代码、公式、专业术语
4. 必须与AI相关（参考上述小学AI概念范围）
5. 如有判断题，针对AI认知误区出题

请生成一道全新的 {type_display} 题目（仅一道），以 JSON 格式输出：
{output_format}"""

OUTPUT_FORMATS = {
    "single_choice": """{"type": "single_choice", "difficulty": "primary", "subject": "知识点", "knowledge_points": ["..."], "dimension": "技术实现|人智观念|智能思维|伦理责任", "difficulty_level": "basic|medium", "content": {"stem": "题干（场景化，小学生能懂）", "options": [{"label": "A", "text": "选项"}, {"label": "B", "text": "选项"}, {"label": "C", "text": "选项"}, {"label": "D", "text": "选项"}]}, "answer": {"correct": "A"}, "explanation": "用小学生能懂的语言解释为什么选这个答案", "images": []}""",
    "multi_choice": """{"type": "multi_choice", "difficulty": "primary", "subject": "知识点", "knowledge_points": ["..."], "dimension": "技术实现|人智观念|智能思维|伦理责任", "difficulty_level": "basic|medium", "content": {"stem": "题干", "options": [{"label": "A", "text": "选项"}, {"label": "B", "text": "选项"}, {"label": "C", "text": "选项"}, {"label": "D", "text": "选项"}, {"label": "E", "text": "选项"}]}, "answer": {"correct": ["A", "C"]}, "explanation": "解析", "images": []}""",
    "fill_blank": """{"type": "fill_blank", "difficulty": "primary", "subject": "知识点", "knowledge_points": ["..."], "dimension": "技术实现|人智观念|智能思维|伦理责任", "difficulty_level": "basic|medium", "content": {"stem": "题干，用___表示填空（1-2个空即可）"}, "answer": {"blanks": ["答案1", "答案2"]}, "explanation": "解析", "images": []}""",
    "true_false": """{"type": "true_false", "difficulty": "primary", "subject": "知识点", "knowledge_points": ["..."], "dimension": "技术实现|人智观念|智能思维|伦理责任", "difficulty_level": "basic|medium", "content": {"stem": "一句判断正误的陈述句（小学生能理解的AI小知识）"}, "answer": {"correct": true或false}, "explanation": "解析", "images": []}""",
    "matching": """{"type": "matching", "difficulty": "primary", "subject": "知识点", "knowledge_points": ["..."], "dimension": "技术实现|人智观念|智能思维|伦理责任", "difficulty_level": "basic|medium", "content": {"stem": "请将左侧与右侧正确连线", "left_items": ["左1", "左2", "左3", "左4"], "right_items": ["右1", "右2", "右3", "右4"]}, "answer": {"matches": [{"left": 0, "right": 0}, {"left": 1, "right": 1}]}, "explanation": "解析", "images": []}""",
    "simulation": """{"type": "simulation", "difficulty": "primary", "subject": "知识点", "knowledge_points": ["..."], "dimension": "技术实现|人智观念|智能思维|伦理责任", "difficulty_level": "basic|medium", "content": {"stem": "生活场景描述，让小学生思考AI如何解决这个问题", "steps": ["步骤1: 观察问题", "步骤2: 思考方案", "步骤3: 给出答案"], "expected_answer": "预期的答案或推理过程"}, "answer": {"correct": "预期答案"}, "explanation": "解析", "images": []}""",
}


def _format_answer_for_prompt(qtype: str, answer_text: str, options_text: str) -> str:
    """格式化答案用于 prompt 展示。"""
    if not answer_text:
        return "(无)"

    if qtype == "single_choice":
        return f"正确答案: {answer_text}"
    if qtype == "multi_choice":
        return f"正确答案: {answer_text}"
    if qtype == "fill_blank":
        return f"填空答案: {answer_text}"
    if qtype == "true_false":
        return f"答案: {answer_text}"
    if qtype == "matching":
        return f"配对: {answer_text}"
    return answer_text


def rewrite_one_question(original_q: dict) -> dict | None:
    """改造单道题目为小学难度。

    Args:
        original_q: 驳回题目的原始数据（经由 excel_processor.build_full_question 生成）

    Returns:
        改造后的完整题目 dict，失败返回 None
    """
    qtype = original_q["type"]
    qid = original_q["id"]
    type_display = TYPE_DISPLAY.get(qtype, qtype)
    diff_display = DIFF_DISPLAY.get(original_q.get("difficulty", "junior"), "unknown")
    output_format = OUTPUT_FORMATS.get(qtype, OUTPUT_FORMATS["single_choice"])

    prompt = REWRITE_PROMPT.format(
        primary_examples=PRIMARY_EXAMPLES,
        output_standard=OUTPUT_STANDARD,
        type_display=type_display,
        diff_display=diff_display,
        subject=original_q.get("subject", "未知"),
        stem=original_q.get("content", {}).get("stem", "")[:500],
        answer=_format_answer_for_prompt(
            qtype,
            original_q.get("answer_text", ""),
            original_q.get("options_text", ""),
        ),
        suggestion=original_q.get("suggestion", "(无可用的驳回建议)"),
        output_format=output_format,
    )

    for attempt in range(3):
        try:
            response = chat(
                [{"role": "user", "content": prompt}],
                temperature=0.8, max_tokens=2500, json_mode=True,
            )
            result = json.loads(response)

            # 支持 {"questions": [...]} 或直接的题目对象
            new_q = result.get("questions", [result])[0] if "questions" in result else result

            # 确保必要字段（用新 UUID，不覆盖原题）
            new_q["id"] = uuid.uuid4().hex[:8]
            new_q.setdefault("type", qtype)
            new_q["difficulty"] = "primary"  # 强制小学
            new_q.setdefault("subject", original_q.get("subject", ""))
            new_q.setdefault("knowledge_points", [original_q.get("subject", "")])
            new_q.setdefault("source", f"rejected_primary_rewrite:{original_q.get('source', 'unknown')}")
            new_q.setdefault("explanation", "")
            new_q.setdefault("images", [])
            new_q.setdefault("quality_score", None)
            new_q.setdefault("retry_count", 0)

            # 确保 content 结构存在
            if "content" not in new_q:
                new_q["content"] = {"stem": ""}

            return new_q

        except (json.JSONDecodeError, KeyError) as e:
            if attempt < 2:
                continue
            print(f"   ⚠️ 改造失败 (尝试{attempt+1}/3): {e}")

    return None
