"""团队队长 Agent：一次性规划全流程，支持并发派发。"""
import json
from state import QuestionerState
from llm_client import chat
from config.apikey import EVALUATION_MODEL

TEAM_LEADER_PROMPT = """你是中小学AI竞赛出题系统的团队队长。根据当前状态，一次性输出完整的执行计划。

## 可调度的 Worker

| Worker | 职责 | 什么时候派 |
|--------|------|-----------|
| knowledge_splitter | 拆分知识点为可出题的考点 | knowledge_points 为空且有源文件 |
| question_leader | 制定出题计划 | 有知识点但 question_plan 为空 |
| question_generator | 生成题目 | 有出题计划且未生成完 |
| quality_reviewer | 评审已生成的题目 | 有新题目未评审 |
| difficulty_judge | 评判难度+标签 | 全部生成完+评审完 |
| storage | 入库 | 全部评判完 |

## 规划原则

1. **一次输出完整计划**：把所有需要做的步骤一次性列出来，不要每次只想一步
2. **可以并发的一起派**：generator 和 reviewer 可以多批次并发执行
3. **异常由规则兜底**：你不需要操心重试/失败，系统会自动处理
4. **目标明确**：根据 question_plan 计算出目标总题数

## ★ 知识点出题模式（source_type=knowledge_point）

流程固定为：
knowledge_splitter（如未拆分）→ question_leader（如未规划）→ generator → reviewer → judge → storage

## 输出 JSON

{{
  "plan": {{
    "total_questions": N,           // 计划总题数
    "current_phase": "generate|review|judge|store|done",
    "next_steps": ["generator", "reviewer"],  // 可并发的一起列出
    "batches": 3,                    // 建议并发批次数
    "instruction": "给下游的指引"
  }}
}}

当前状态：
{state_summary}

用户需求：{user_request}

请输出以上JSON格式。
"""


def _rule_fallback(state: dict) -> dict:
    """JSON 解析失败时的规则兜底。不再 FINISH，而是根据 state 推断下一步。"""
    qs = state.get("generated_questions", [])
    reviews = state.get("review_results", [])
    plan = state.get("question_plan", {})
    kps = state.get("knowledge_points", [])

    total_planned = plan.get("total", 0)
    if not total_planned and plan:
        total_planned = sum(
            spec.get("count", 0) if isinstance(spec, dict) else spec
            for qtype, spec in plan.items() if qtype != "total"
        )

    # 未拆分知识点
    if not kps:
        return {"next_agent": "knowledge_splitter", "instruction": "拆分知识点",
                "history": ["team_leader(fallback): → knowledge_splitter"]}

    # 未规划
    if not plan:
        return {"next_agent": "question_leader", "instruction": "制定出题计划",
                "history": ["team_leader(fallback): → question_leader"]}

    # 有题未评审
    reviewed_ids = {r["question_id"] for r in reviews if isinstance(r, dict) and "question_id" in r}
    unreviewed = [q for q in qs if q.get("id") not in reviewed_ids]
    if unreviewed:
        return {"next_agent": "quality_reviewer", "instruction": f"评审{len(unreviewed)}道题",
                "history": ["team_leader(fallback): → reviewer"]}

    # 未生成完
    if total_planned > 0 and len(qs) < total_planned:
        return {"next_agent": "question_generator", "instruction": f"继续生成({len(qs)}/{total_planned})",
                "history": ["team_leader(fallback): → generator"]}

    # 全部完成：生成完+评审完
    if reviews and len(qs) >= total_planned > 0:
        return {"next_agent": "difficulty_judge", "instruction": "评判难度+标签",
                "history": ["team_leader(fallback): → judge"]}

    # 还有题未生成 → 继续生成（而不是 FINISH）
    if total_planned > 0 and len(qs) < total_planned:
        return {"next_agent": "question_generator", "instruction": f"继续生成({len(qs)}/{total_planned})",
                "history": ["team_leader(fallback): → generator"]}

    return {"next_agent": "FINISH", "instruction": "流程结束",
            "history": ["team_leader(fallback): → FINISH"]}


def team_leader_node(state: QuestionerState) -> dict:
    """★ 2026-07 修复：Graph A/C 的实际路由由 graphs._sub_router（确定性状态机）完成，
    本节点返回的 next_agent 不参与路由。此前每轮都调一次 LLM（v4-pro 推理模型
    max_tokens=500 极易空串→内部重试5次），结果却被丢弃，纯浪费时间和费用。
    现直接走规则推断，保留 history 记录。如需恢复 LLM 规划，调用 _llm_plan(state)。"""
    return _rule_fallback(state)


def _llm_plan(state: QuestionerState) -> dict:
    user_request = state["user_request"]
    history = state.get("history", [])
    source_files = state.get("source_files", [])
    pending = len(state.get("pending_questions", []))
    review_count = len(state.get("review_results", []))
    qs_count = len(state.get("generated_questions", []))
    kp_count = len(state.get("knowledge_points", []))
    plan = state.get("question_plan", {})
    total_planned = plan.get("total", 0) or sum(
        spec.get("count", 0) if isinstance(spec, dict) else spec
        for qtype, spec in plan.items() if qtype != "total"
    )

    state_summary = {
        "有源文件": len(source_files) if source_files else 0,
        "已处理材料": len(state.get("processed_materials", [])),
        "已有知识点": kp_count,
        "已生成题目": qs_count,
        "计划总题数": total_planned,
        "已有出题计划": bool(plan),
        "待处理题目": pending,
        "已评审": review_count,
        "历史步骤": history[-5:],
    }

    prompt = TEAM_LEADER_PROMPT.format(
        state_summary=json.dumps(state_summary, ensure_ascii=False),
        user_request=user_request,
    )

    response = chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": "请输出JSON"}],
        temperature=0.3, max_tokens=500, json_mode=False, model=EVALUATION_MODEL,
    )

    # ★ 解析 LLM 决策，失败用规则兜底
    try:
        decision = json.loads(response)
    except json.JSONDecodeError:
        return _rule_fallback(state)

    plan_info = decision.get("plan", decision)
    next_steps = plan_info.get("next_steps", [])
    instruction = plan_info.get("instruction", "")

    # 取第一个 step 作为当前路由
    if next_steps:
        next_agent = next_steps[0]
    else:
        next_agent = plan_info.get("current_phase", "FINISH")

    # 映射 agent 名
    agent_map = {
        "knowledge_splitter": "knowledge_splitter",
        "question_leader": "question_leader",
        "generator": "generator",
        "question_generator": "generator",
        "reviewer": "quality_reviewer",
        "quality_reviewer": "quality_reviewer",
        "judge": "judge",
        "difficulty_judge": "judge",
        "storage": "storage",
        "store": "storage",
        "done": "FINISH",
        "finish": "FINISH",
    }
    next_agent = agent_map.get(next_agent, "FINISH")

    log_msg = f"team_leader: → {next_agent}"
    if len(next_steps) > 1:
        log_msg += f" (后续: {', '.join(next_steps[1:])})"

    return {
        "next_agent": next_agent if next_agent != "FINISH" else "__end__",
        "instruction": instruction,
        "history": [log_msg],
    }
