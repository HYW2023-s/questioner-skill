"""三套独立 LangGraph + 改写管线。每个 graph 内置副指挥家做动态调整。"""
from langgraph.graph import StateGraph, END
from state import QuestionerState
from agents.team_leader import team_leader_node
from agents.material_processor import material_processor_node
from agents.knowledge_splitter import knowledge_splitter_node
from agents.question_leader import question_leader_node
from agents.quality_reviewer import quality_reviewer_node
from agents.difficulty_judge import difficulty_judge_node
from agents.langgraph_generator import question_generator_node
from agents.langgraph_storage import storage_node


def _make_image_node():
    def image_node(state):
        return {"images_generated": True, "history": ["image: 跳过（生成已暂停）"]}
    return image_node


# 副指挥家路由：确定性优先级状态机
def _sub_router(state):
    from agents.langgraph_generator import plan_remaining_count

    pending = state.get("pending_questions", [])
    qs = state.get("generated_questions", [])
    reviews = state.get("review_results", [])

    plan = state.get("question_plan", {})
    total_planned = plan.get("total", 0)
    if not total_planned:
        total_planned = sum(
            spec.get("count", 0) if isinstance(spec, dict) else spec
            for qtype, spec in plan.items() if qtype != "total"
        )

    # 防死循环：gen+review 总轮数不超过 total_planned/5 + 10
    total_rounds = sum(1 for h in state.get("history", [])
                       if h.startswith("generator") or h.startswith("quality_reviewer"))
    max_rounds = max(total_planned // 5 + 10, 20)

    # ★ 优先级 1：有重生成队列 → 重生成
    if pending and reviews:
        return "generator"

    # ★ 优先级 2：有未评审的题 → 立即评审（生成一批评一批）
    reviewed_ids = {r["question_id"] for r in reviews
                    if isinstance(r, dict) and "question_id" in r}
    unreviewed = [q for q in qs if q.get("id") not in reviewed_ids]
    if unreviewed:
        return "reviewer"

    # ★ 优先级 3：计划中还有未完成的生成任务 → 继续生成
    # （按题型×知识点追踪剩余任务，不用 len(qs)<total——重生成会让总数虚高，
    #   导致计划末尾的题型如 essay_question 被饿死）
    remaining = plan_remaining_count(state)
    if remaining > 0 and total_rounds < max_rounds:
        return "generator"

    # ★ 优先级 4：生成完成 或 轮次触顶 → 用已有题目走评判+入库收尾
    # （关键：触顶时若某题型对该学科反复生成失败，remaining 会一直 >0，
    #   此前直接 END 会跳过 judge/storage，导致题目不入库、batch_id 为空。
    #   改为带着已生成的题目正常收尾。）
    if reviews and (remaining <= 0 or total_rounds >= max_rounds):
        return "judge"

    # ★ 优先级 5：首次启动
    if not qs and not reviews and not pending:
        kps = state.get("knowledge_points", [])
        if kps and plan and total_planned > 0:
            return "generator"

    return END


# ============================================================
# Graph A：教材出题
# ============================================================
def build_textbook_graph():
    g = StateGraph(QuestionerState)
    g.add_node("sub_leader", team_leader_node)
    g.add_node("material_processor", material_processor_node)
    g.add_node("knowledge_splitter", knowledge_splitter_node)
    g.add_node("question_leader", question_leader_node)
    g.add_node("generator", question_generator_node)
    g.add_node("reviewer", quality_reviewer_node)
    g.add_node("judge", difficulty_judge_node)
    g.add_node("image", _make_image_node())
    g.add_node("storage", storage_node)

    g.set_entry_point("material_processor")
    g.add_edge("material_processor", "knowledge_splitter")
    g.add_edge("knowledge_splitter", "question_leader")
    g.add_edge("question_leader", "sub_leader")
    g.add_conditional_edges("sub_leader", _sub_router, {
        "generator": "generator", "reviewer": "reviewer", "image": "image",
        "judge": "judge", END: END,
    })
    g.add_edge("generator", "sub_leader")
    g.add_edge("reviewer", "sub_leader")
    g.add_edge("image", "sub_leader")
    g.add_edge("judge", "storage")
    g.add_edge("storage", END)
    return g.compile()


# ============================================================
# Graph C：知识点出题
# ============================================================
def build_knowledge_graph():
    g = StateGraph(QuestionerState)
    g.add_node("sub_leader", team_leader_node)
    g.add_node("knowledge_splitter", knowledge_splitter_node)
    g.add_node("question_leader", question_leader_node)
    g.add_node("generator", question_generator_node)
    g.add_node("reviewer", quality_reviewer_node)
    g.add_node("judge", difficulty_judge_node)
    g.add_node("image", _make_image_node())
    g.add_node("storage", storage_node)

    g.set_entry_point("knowledge_splitter")
    g.add_edge("knowledge_splitter", "question_leader")
    g.add_edge("question_leader", "sub_leader")
    g.add_conditional_edges("sub_leader", _sub_router, {
        "generator": "generator", "reviewer": "reviewer", "image": "image",
        "judge": "judge", END: END,
    })
    g.add_edge("generator", "sub_leader")
    g.add_edge("reviewer", "sub_leader")
    g.add_edge("image", "sub_leader")
    g.add_edge("judge", "storage")
    g.add_edge("storage", END)
    return g.compile()


# ============================================================
# Graph B：改写模式 — 不走 LangGraph，Python 直连
# ============================================================
