"""驳回改造 Agent：根据驳回分析结果，带原题上下文 + 评委反馈做针对性修改。

核心原则：
  1. 评委提到的 → 必须改
  2. 评委没提到的 → 保持不动
  3. 保持题型不变
  4. 保持原知识点不变
"""

import json
import uuid
from llm_client import chat
from config.apikey import GENERATION_MODEL

TYPE_OUTPUT_FORMATS = {
    "single_choice": '{"type":"single_choice","difficulty":"junior","subject":"知识点","content":{"stem":"题干","options":[{"label":"A","text":"..."},{"label":"B","text":"..."},{"label":"C","text":"..."},{"label":"D","text":"..."}]},"answer":{"correct":"A"},"explanation":"解析","images":[]}',
    "multi_choice": '{"type":"multi_choice","difficulty":"junior","subject":"知识点","content":{"stem":"题干","options":[{"label":"A","text":"..."},{"label":"B","text":"..."},{"label":"C","text":"..."},{"label":"D","text":"..."},{"label":"E","text":"..."}]},"answer":{"correct":["A","C"]},"explanation":"解析","images":[]}',
    "fill_blank": '{"type":"fill_blank","difficulty":"junior","subject":"知识点","content":{"stem":"题干，用___表示填空"},"answer":{"blanks":["答案"]},"explanation":"解析","images":[]}',
    "true_false": '{"type":"true_false","difficulty":"junior","subject":"知识点","content":{"stem":"陈述句"},"answer":{"correct":true},"explanation":"解析","images":[]}',
    "matching": '{"type":"matching","difficulty":"junior","subject":"知识点","content":{"stem":"请连线","left_items":["左1","左2","左3"],"right_items":["右1","右2","右3"]},"answer":{"matches":[{"left":0,"right":0}]},"explanation":"解析","images":[]}',
    "simulation": '{"type":"simulation","difficulty":"junior","subject":"知识点","content":{"stem":"场景","steps":["步骤"],"expected_answer":"答案"},"answer":{"correct":"答案"},"explanation":"解析","images":[]}',
}

REWRITE_PROMPT = """你是AI竞赛题目改造专家。根据评委驳回意见，对题目进行针对性修改。

=== 核心原则 ===
1. 评委提到的 → 必须改
2. 评委没提到的 → 保持不动
3. 保持题型不变（{qtype}）
4. 保持原知识点不变
5. 如果指定了新难度 → 调整题干语言和选项复杂度

=== 原题 ===
题型：{qtype}
难度：{difficulty}
知识点：{subject}
题干：{stem}
选项：{options_text}
答案：{answer_text}
解析：{explanation_text}
原图：{has_images}

=== 评委驳回原因 ===
{suggestion}

=== 改造策略 ===
策略：{strategy}
具体要改：{action_items}
图片操作：{image_action}
难度调整：{difficulty_adjust}

请输出改造后的完整题目 JSON，格式：
{output_format}

注意：
- 只改评委提到的内容，其他保持原样
- 如果 difficulty_adjust 不为空，新题 difficulty 字段填指定的难度
- 如果 image_action 是 remove，images 字段填空数组 []

请严格按照以上JSON格式输出，以左花括号开头。"""


def rewrite_one_rejected(question: dict, suggestion: str, analysis: dict) -> dict | None:
    """改造单道驳回题。

    Args:
        question: 原题 dict（从 DB 查出的完整题目）
        suggestion: 评委驳回建议
        analysis: reject_analyzer 的输出 {strategy, action_items, image_action, difficulty_adjust}

    Returns:
        改造后的完整题目 dict，失败返回 None
    
请严格按照以上JSON格式输出，以左花括号开头。
"""
    qtype = question.get("question_type", question.get("type", "single_choice"))
    difficulty = question.get("difficulty", "junior")
    subject = question.get("subject", "")
    stem = (question.get("stem") or "")[:500]
    options_text = (question.get("options_text") or "")[:500]
    answer_text = (question.get("answer_text") or "")[:300]
    explanation_text = (question.get("explanation_text") or "")[:300]
    images = question.get("images", "")
    has_images = "有" if images else "无"

    output_format = TYPE_OUTPUT_FORMATS.get(qtype, TYPE_OUTPUT_FORMATS["single_choice"])

    strategy = analysis.get("strategy", "general_rewrite")
    action_items = analysis.get("action_items", [])
    image_action = analysis.get("image_action", "keep")
    difficulty_adjust = analysis.get("difficulty_adjust")

    if isinstance(action_items, list):
        action_items_str = "\n".join(f"  - {item}" for item in action_items)
    else:
        action_items_str = str(action_items)

    prompt = REWRITE_PROMPT.format(
        qtype=qtype,
        difficulty=difficulty,
        subject=subject,
        stem=stem,
        options_text=options_text,
        answer_text=answer_text,
        explanation_text=explanation_text,
        has_images=has_images,
        suggestion=suggestion[:500],
        strategy=strategy,
        action_items=action_items_str,
        image_action=image_action,
        difficulty_adjust=difficulty_adjust or "不变",
        output_format=output_format,
    )

    for attempt in range(3):
        try:
            response = chat(
                [{"role": "user", "content": prompt}],
                temperature=0.7, max_tokens=2500, json_mode=False, model=GENERATION_MODEL,
            )
            result = json.loads(response)

            # 支持 {"questions": [...]} 或直接题目对象
            new_q = result.get("questions", [result])[0] if "questions" in result else result

            # 确保必要字段
            new_q["id"] = uuid.uuid4().hex[:8]
            new_q.setdefault("type", qtype)
            new_q.setdefault("subject", subject)
            new_q.setdefault("knowledge_points", [subject] if subject else [])
            new_q.setdefault("explanation", "")
            new_q.setdefault("images", [])
            new_q.setdefault("quality_score", None)
            new_q.setdefault("retry_count", 0)

            # 难度调整
            if difficulty_adjust and difficulty_adjust in ("primary", "junior", "senior"):
                new_q["difficulty"] = difficulty_adjust
            else:
                new_q.setdefault("difficulty", difficulty)

            # 图片操作
            if image_action == "remove":
                new_q["images"] = []
            elif image_action == "keep" and images:
                new_q["images"] = images if isinstance(images, list) else [images]

            # 确保 content 结构存在
            if "content" not in new_q:
                new_q["content"] = {"stem": stem}

            return new_q

        except (json.JSONDecodeError, KeyError):
            continue

    return None
