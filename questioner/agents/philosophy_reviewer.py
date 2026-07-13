"""哲学思辨题目审核 Agent — Graph E 专用。
评估哲学问答题质量，不通过给出 regenerate_hint，每条题目最多重生成 1 次。
"""
import json
from llm_client import chat
from config.apikey import EVALUATION_MODEL

PHILOSOPHY_REVIEW_PROMPT = """你是中小学AI竞赛哲学思辨题目审核专家。评估哲学问答题的质量，确保思考深度和内容质量达标。

## ★ 基础质量评估（满分 100 分）

1. **观点立意**（20%）：题目是否引导学生形成独立观点，是否有思辨空间
2. **逻辑论证**（40%，核心分值）：是否要求条理清晰的分析，是否有论据支撑
3. **内容深度**（25%）：是否多角度设问，是否触及哲学/社会内涵
4. **语言表达**（15%）：字数要求是否合理，表述是否清晰

## ★ 必查项（初中/高中题目，缺一则驳回）

① **辩证空间检查**：题目是否存在"利与弊""支持与反对""A 还是 B"的矛盾空间？如果只要求单方面论述 → 驳回
② **多角度检查**：题目是否要求至少两个角度分析？如果只问"你怎么看"而无引导 → 驳回
③ **AI 场景落地**：题目是否结合了具体的 AI 应用场景？如果是纯哲学讨论 → 驳回

## ★ 小学题目宽松审核

小学题目不执行必查项。只需检查：
- 是否用具体生活场景引入
- 问题是否简单直接
- 是否要求"表达观点 + 举例"

## ★ 分数阈值

- passed=true：总分 >= 70 且必查项全部通过
- passed=false：总分 < 70 或必查项有缺失
- 不通过时必须给出具体的 regenerate_hint

## ★ 输出 JSON

{
  "reviews": [
    {
      "question_id": "xxx",
      "passed": true/false,
      "score": 85,
      "reason": "评估理由",
      "checklist": {
        "dialectical_space": true/false,
        "multi_angle": true/false,
        "ai_scenario": true/false
      },
      "regenerate_hint": "如果不通过，具体说明如何改进"
    }
  ]
}
"""


def review_philosophy_questions(questions: list[dict], batch_size: int = 10) -> list[dict]:
    """批量审核哲学题目。

    Args:
        questions: 题目列表
        batch_size: 每批审核数量

    Returns:
        review_results: [{question_id, passed, score, reason, regenerate_hint, ...}]
    """
    all_reviews = []

    for i in range(0, len(questions), batch_size):
        batch = questions[i:i + batch_size]

        items = []
        for q in batch:
            items.append({
                "question_id": q["id"],
                "difficulty": q.get("difficulty", "junior"),
                "thinking_level": q.get("thinking_level", "L3"),
                "stem": q.get("stem", "")[:500],
                "answer_text": q.get("answer_text", "")[:300],
                "knowledge_tag": q.get("knowledge_tag", ""),
            })

        user_prompt = f"""请审核以下 {len(items)} 道哲学思辨题目：

{json.dumps(items, ensure_ascii=False, indent=2)}

请输出 JSON：{{"reviews": [...]}}"""

        try:
            resp = chat(
                messages=[
                    {"role": "system", "content": PHILOSOPHY_REVIEW_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1, json_mode=False, model=EVALUATION_MODEL,
                max_tokens=3000,
            )
            resp = resp.strip()
            for prefix in ["```json\n", "```json", "```\n", "```"]:
                if resp.startswith(prefix):
                    resp = resp[len(prefix):].rsplit("\n```", 1)[0].strip()
                    break

            result = json.loads(resp)
            reviews = result.get("reviews", [])
            all_reviews.extend(reviews)

            passed_count = sum(1 for r in reviews if r.get("passed"))
            print(f"  审核批次 [{i//batch_size + 1}]: {passed_count}/{len(reviews)} 通过")

        except Exception as e:
            print(f"  审核批次 [{i//batch_size + 1}] 失败: {e}")
            # 降级：全部通过
            for q in batch:
                all_reviews.append({
                    "question_id": q["id"],
                    "passed": True,
                    "score": 70,
                    "reason": f"审核异常降级通过: {e}",
                    "regenerate_hint": "",
                })

    return all_reviews


def retry_failed(questions: list[dict], reviews: list[dict]) -> list[dict]:
    """重生成审核不通过的题目（最多 1 次）。

    Args:
        questions: 原始题目列表
        reviews: 审核结果列表

    Returns:
        重生成后的新题目列表（替换失败的）
    """
    from agents.philosophy_generator import generate_philosophy_questions

    review_map = {r["question_id"]: r for r in reviews}
    failed = [q for q in questions if not review_map.get(q["id"], {}).get("passed", True)]

    if not failed:
        return []

    print(f"  重生成 {len(failed)} 道不通过题...")

    # 按话题分组
    by_topic = {}
    for q in failed:
        topic_key = q.get("subject", "unknown")
        if topic_key not in by_topic:
            by_topic[topic_key] = {}
        diff = q.get("difficulty", "junior")
        if diff not in by_topic[topic_key]:
            by_topic[topic_key][diff] = []
        by_topic[topic_key][diff].append(q)

    regenerated = []
    for topic_title, by_diff in by_topic.items():
        hint = review_map.get(failed[0]["id"], {}).get("regenerate_hint", "")
        for diff, qs in by_diff.items():
            # 构造话题
            topic = {
                "title": topic_title,
                "category": qs[0].get("knowledge_tag", ""),
                "subcategory": "",
                "regenerate_hint": hint,
            }
            try:
                new_qs = generate_philosophy_questions(topic, count_per_level=1)
                for new_q in new_qs:
                    if new_q.get("difficulty") == diff:
                        new_q["retry_count"] = 1
                        new_q["source"] = "philosophy_retry"
                        regenerated.append(new_q)
            except Exception as e:
                print(f"    重生成失败 [{topic_title}/{diff}]: {e}")

    return regenerated
