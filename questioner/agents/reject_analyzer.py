"""驳回分析 Agent：LLM 分析评委驳回原因，输出改造策略和具体操作项。

职责：
  读原题 + 评委反馈 → LLM 判断 → 输出结构化改造策略

输出包含 image_action 三态：
  - keep: 保留原图
  - remove: 清空图片（评委说不需要/删掉）
  - regenerate: 重新配图（评委说图不对/换图）
"""

import json
from llm_client import chat
from config.apikey import EVALUATION_MODEL

REJECT_ANALYZE_PROMPT = """你是AI竞赛题目审核专家。分析以下驳回记录，输出改造策略。

输入：
- 原题完整信息（题型、难度、知识点、题干、选项、答案等）
- 评委驳回原因

输出 JSON：
{
  "strategy": "stem_fix | answer_fix | difficulty_adjust | general_rewrite",
  "action_items": ["具体要改的地方，每项一句话"],
  "image_action": "keep | remove | regenerate",
  "difficulty_adjust": null 或 "primary|junior|senior",
  "summary": "一句话总结改造方向"
}

分析原则：
1. 图片判断：
   - 评委说"删图/不需要配图/去掉图片" → image_action="remove"
   - 评委说"图不对/换图/图片不一致/增加图/图片文字重复/图与题目不符" → image_action="regenerate"
   - 评委没提到图片 → image_action="keep"
2. 难度判断：
   - 评委说"给高中/改高中/高中难度" → difficulty_adjust="senior"
   - 评委说"给初中/改初中" → difficulty_adjust="junior"
   - 评委说"给小学/改小学" → difficulty_adjust="primary"
   - 评委说"太难/太简单/超纲/不适合这个学段" → 适当调整
   - 评委没提难度 → difficulty_adjust=null
3. 策略判断：
   - 评委说答案/选项问题（不唯一/歧义/错误/选项无区分度） → strategy="answer_fix"
   - 评委说题干/表述/不清晰/绝对词/不够准确 → strategy="stem_fix"
   - 评委说难度/学段/超纲/过于简单 → strategy="difficulty_adjust"
   - 其他复杂情况或多问题并存 → strategy="general_rewrite"
4. 多个问题并存时，action_items 列出所有要改的，strategy 取最核心的
请严格按照以上JSON格式输出，以左花括号开头。"""


def analyze_rejection(question: dict, suggestion: str) -> dict | None:
    """分析一条驳回记录，返回改造策略。

    Args:
        question: 原题完整 dict（包含 type/difficulty/subject/stem/options_text/answer_text/explanation_text）
        suggestion: 评委驳回建议

    Returns:
        {strategy, action_items, image_action, difficulty_adjust, summary} 或 None
    """
    # 构建原题摘要
    qtype = question.get("question_type", question.get("type", "unknown"))
    difficulty = question.get("difficulty", "unknown")
    subject = question.get("subject", "")
    stem = (question.get("stem") or "")[:400]
    answer_text = (question.get("answer_text") or "")[:200]
    options_text = (question.get("options_text") or "")[:300]
    explanation_text = (question.get("explanation_text") or "")[:200]

    question_summary = json.dumps({
        "题型": qtype,
        "难度": difficulty,
        "知识点": subject,
        "题干": stem,
        "选项": options_text,
        "答案": answer_text,
        "解析": explanation_text,
    }, ensure_ascii=False, indent=2)

    prompt = f"""原题信息：
{question_summary}

评委驳回原因：
{suggestion[:500]}

请分析并输出 JSON。
请严格按照以上JSON格式输出，以左花括号开头。
"""

    for attempt in range(3):
        try:
            response = chat(
                [
                    {"role": "system", "content": REJECT_ANALYZE_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3, max_tokens=500, json_mode=False, model=EVALUATION_MODEL,
            )
            result = json.loads(response)
            result.setdefault("strategy", "general_rewrite")
            result.setdefault("action_items", [suggestion[:100]])
            result.setdefault("image_action", "keep")
            result.setdefault("difficulty_adjust", None)
            result.setdefault("summary", suggestion[:50])
            return result
        except (json.JSONDecodeError, KeyError):
            continue

    return None
