"""LangGraph 共享状态定义。所有 Agent 通过读写此 State 协作。"""
from typing import TypedDict, Annotated, Sequence
import operator


class Question:
    """单道题目的数据结构。"""
    id: str
    type: str  # single_choice | multi_choice | fill_blank | true_false | matching | simulation
    difficulty: str  # primary | junior | senior
    subject: str
    knowledge_points: list[str]
    content: dict
    answer: dict
    explanation: str
    images: list[str]
    quality_score: float | None
    retry_count: int


def ided_add(existing: list, new: list) -> list:
    """幂等追加：有id的dict按id去重，无id的dict直接追加，非dict静默丢弃。"""
    if new is None:
        return list(existing)
    seen = {item["id"] for item in existing if isinstance(item, dict) and "id" in item}
    result = list(existing)
    for item in new:
        if not isinstance(item, dict):
            continue
        if "id" in item:
            if item["id"] not in seen:
                result.append(item)
                seen.add(item["id"])
        else:
            # 无id的dict（如knowledge_points）直接追加，不检查重复
            result.append(item)
    return result


def set_add(existing: set, new: set) -> set:
    """集合合并 reducer。"""
    if new is None:
        return existing or set()
    if existing is None:
        return set(new)
    return existing | set(new)


class QuestionerState(TypedDict):
    # === 用户输入 ===
    user_request: str
    source_type: str  # textbook | knowledge_point | contest_reference
    source_files: list[str]

    # === 资料处理结果 ===
    processed_materials: Annotated[list[dict], ided_add]
    knowledge_points: Annotated[list[dict], ided_add]

    # === 出题计划 ===
    question_plan: dict  # {question_type: {count, difficulty, kp_ids}}
    target_total: int  # 用户指定的目标总题数（0=按每知识点45题标准）

    # === 题目生成（并行写入，幂等 reducer） ===
    generated_questions: Annotated[list[dict], ided_add]

    # === 质量控制 ===
    review_results: Annotated[list[dict], ided_add]

    # === 批次管理 ===
    current_batch_id: str
    status: str  # pending | processing | completed | failed

    # === 路由控制 ===
    next_agent: str
    instruction: str
    history: Annotated[list[str], operator.add]

    # === 题目改造队列 ===
    # reducer: 新值替换旧值。空 list 也有效（表示清空队列），None 表示不更新
    pending_questions: Annotated[list[dict], lambda old, new: new if new is not None else old]

    # === 难度评判报告 ===
    difficulty_report: dict

    # === 内部标记 ===
    _split_done: bool  # knowledge_splitter 幂等标记

    # === 入库追踪 ===
    stored_question_ids: Annotated[set, set_add]

    # === 错误处理 ===
    errors: Annotated[list[str], operator.add]
