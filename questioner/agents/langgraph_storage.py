"""LangGraph 存储节点：入库前自动补全标注，然后写入 MySQL。"""
from state import QuestionerState
from agents.storage import create_batch, save_question, finalize_batch
import time, json


def _fill_annotations(questions: list[dict], state: QuestionerState):
    """入库前补全每道题的标注字段：quality_score / difficulty_tier / knowledge_tag。"""
    reviews = state.get("review_results", [])
    review_map = {}
    for r in reviews:
        if isinstance(r, dict) and r.get("question_id"):
            review_map[r.get("question_id")] = r

    for q in questions:
        # 1. quality_score
        if q.get("quality_score") is None:
            r = review_map.get(q.get("id"))
            if r and r.get("score") is not None:
                q["quality_score"] = r["score"]

        # 2. difficulty_tier：从 reviewer 的 suggested_tier 取
        if q.get("difficulty_tier") is None:
            r = review_map.get(q.get("id"))
            if r and r.get("suggested_tier") is not None:
                q["difficulty_tier"] = r["suggested_tier"]

        # 3. knowledge_tag：优先用已有的，其次从 question_leader 规划中取
        if not q.get("knowledge_tag"):
            # 用 subject 作为默认标签
            subject = q.get("subject", "") or q.get("knowledge_tag", "") or ""
            if subject:
                q["knowledge_tag"] = subject

        # 4. curriculum_theme：从 difficulty_judge 报告中补
        if not q.get("curriculum_theme"):
            report = state.get("difficulty_report", {})
            themes = report.get("curriculum_coverage", [])
            if themes and q.get("difficulty_tier"):
                # 根据难度层级分配到对应课纲主题
                tier = q.get("difficulty_tier", 2)
                idx = min(tier - 1, len(themes) - 1)
                if idx >= 0:
                    q["curriculum_theme"] = themes[idx]


def storage_node(state: QuestionerState) -> dict:
    """入库节点：补全标注 → 写入 MySQL。"""
    questions = state.get("generated_questions", [])
    if not questions:
        return {"history": ["storage: 无题目待入库"]}

    batch_id = state.get("current_batch_id", "")
    if not batch_id:
        user_request = state.get("user_request", "出题")[:30]
        try:
            batch_id = create_batch(f"LangGraph出题-{time.strftime('%H%M')}", "knowledge_point", {})
        except Exception as e:
            # ★ 无 MySQL 优雅降级：题目保留在 state 中，由调用方（如 skill 脚本）导出 JSON/MD
            batch_id = f"nodb_{time.strftime('%m%d%H%M%S')}"
            _fill_annotations(questions, state)
            return {
                "current_batch_id": batch_id,
                "history": [f"storage: MySQL不可用({str(e)[:60]})，跳过入库，"
                            f"{len(questions)} 题保留在内存（batch={batch_id}）"],
            }
        state["current_batch_id"] = batch_id

    # ★ 入库前补全标注
    _fill_annotations(questions, state)

    # 只入库未被存储的（stored_question_ids 由 ided_add reducer 管理）
    stored = state.get("stored_question_ids", set())
    new_qs = [q for q in questions if q["id"] not in stored]

    saved = 0
    for q in new_qs:
        try:
            save_question(batch_id, q)
            stored.add(q["id"])
            saved += 1
        except Exception as e:
            import logging
            logging.getLogger("langgraph_storage").warning(f"入库失败 {q.get('id', '?')}: {e}")

    finalize_batch(batch_id, total=len(stored), passed=saved)

    # 统计标注覆盖率
    tier_filled = sum(1 for q in questions if q.get("difficulty_tier"))
    tag_filled = sum(1 for q in questions if q.get("knowledge_tag"))
    score_filled = sum(1 for q in questions if q.get("quality_score"))

    return {
        "current_batch_id": batch_id,
        "stored_question_ids": stored,
        "history": [f"storage: 入库 {saved} 题, batch={batch_id[:8]}, "
                    f"tier={tier_filled}/{len(questions)}, "
                    f"tag={tag_filled}/{len(questions)}, "
                    f"score={score_filled}/{len(questions)}"],
    }
