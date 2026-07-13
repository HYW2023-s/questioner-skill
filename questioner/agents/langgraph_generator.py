"""LangGraph 题目生成节点：支持两种模式。
  1. 知识点模式：从 knowledge_points + question_plan 直接生成新题
  2. 改写模式：从 processed_materials 读取已有题目逐题改造
"""
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from state import QuestionerState
from agents.question_generators.single_choice import generate_single_choice
from agents.question_generators.multi_choice import generate_multi_choice
from agents.question_generators.fill_blank import generate_fill_blank
from agents.question_generators.true_false import generate_true_false
from agents.question_generators.matching import generate_matching
from agents.question_generators.simulation import generate_simulation
from agents.question_generators.essay_question import generate_essay_question

GENERATORS = {
    "single_choice": generate_single_choice,
    "multi_choice": generate_multi_choice,
    "fill_blank": generate_fill_blank,
    "true_false": generate_true_false,
    "matching": generate_matching,
    "simulation": generate_simulation,
    "essay_question": generate_essay_question,
}


def _retry_failed(failed_questions: list[dict], knowledge_points: list[dict]) -> dict:
    """重生成评审不通过的题目。每道题只重试一次，附上 reviewer 的 regenerate_hint。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def retry_one(q):
        qtype = q.get("type", "single_choice")
        gen_func = GENERATORS.get(qtype)
        if not gen_func:
            return None
        hint = q.get("_regenerate_hint", "")
        kp = {
            "title": q.get("subject", q.get("knowledge_tag", "AI基础")),
            "detail": f"原题不通过原因：{hint}" if hint else f"重新生成：{q.get('content', {}).get('stem', '')[:100]}",
            "grade_level": q.get("difficulty", "junior"),
        }
        try:
            qs = gen_func(kp, q.get("difficulty", "junior"), count=1)
            if qs:
                new_q = qs[0]
                new_q["id"] = uuid.uuid4().hex[:8]
                new_q["source"] = "retry_from:" + q.get("id", "")
                new_q.setdefault("knowledge_tag", q.get("knowledge_tag", ""))
                new_q["retry_count"] = q.get("retry_count", 1)
                new_q["images"] = []  # 配图由 image_generator 统一管理
                return new_q
        except Exception as e:
            import logging
            logging.getLogger("langgraph_generator").warning(f"retry 失败 {q.get('id', '?')}: {e}")
        return None

    new_questions = []
    with ThreadPoolExecutor(max_workers=min(10, len(failed_questions))) as ex:
        futures = {ex.submit(retry_one, q): q for q in failed_questions}
        for f in as_completed(futures):
            try:
                q = f.result()
                if q:
                    new_questions.append(q)
            except Exception:
                pass

    # 清空 pending（这批已经处理过了）
    return {
        "generated_questions": new_questions,
        "pending_questions": [],
        "history": [f"generator(retry): 重生成 {len(new_questions)}/{len(failed_questions)} 题"],
    }


def _rewrite_one(q_orig: dict) -> dict | None:
    qtype = q_orig.get("type", "single_choice")
    gen_func = GENERATORS.get(qtype)
    if not gen_func:
        return None
    kp = {"title": q_orig.get("subject", "AI基础"), "detail": f"原题：{q_orig.get('stem','')[:200]}", "grade_level": q_orig.get("difficulty", "junior")}
    try:
        qs = gen_func(kp, q_orig.get("difficulty", "junior"), count=1)
        for q in qs:
            q["id"] = uuid.uuid4().hex[:8]
            q["source"] = f"rewrite_from:{q_orig.get('id','')}"
            q["images"] = []  # 配图由 image_generator 统一管理
        return qs[0] if qs else None
    except:
        return None


def _remaining_tasks(knowledge_points: list[dict], question_plan: dict,
                     done_questions: list[dict]) -> list[tuple]:
    """计算计划中尚未完成的生成任务列表。

    ★ 关键规则：被重生成替代的原题（存在 source=retry_from:<原id> 的新题）
    不计入完成数，否则"原题+替代题"双计导致总数虚高，排在计划末尾的题型
    （essay_question 等）会被饿死永远不生成。
    """
    tasks = []
    for qtype, spec in question_plan.items():
        if qtype == "total":
            continue
        count = spec.get("count", 0) if isinstance(spec, dict) else spec
        if count <= 0:
            continue
        difficulty = spec.get("difficulty", "junior") if isinstance(spec, dict) else "junior"
        for i in range(count):
            kp = knowledge_points[i % len(knowledge_points)] if knowledge_points else {"title": "AI基础", "detail": ""}
            tasks.append((qtype, kp, difficulty))

    # 被重生成替代的原题 id 集合
    replaced_ids = set()
    for q in done_questions:
        src = str(q.get("source", "")) if isinstance(q, dict) else ""
        if src.startswith("retry_from:"):
            replaced_ids.add(src[len("retry_from:"):])

    completed = {}
    for q in done_questions:
        if not isinstance(q, dict):
            continue
        if q.get("id") in replaced_ids:
            continue  # 已被替代的失败原题不算完成
        key = (q.get("type", ""), q.get("knowledge_tag", ""))
        completed[key] = completed.get(key, 0) + 1

    task_counts = {}
    remaining = []
    for t in tasks:
        key = (t[0], t[1].get("title", ""))
        done_n = completed.get(key, 0)
        cur_n = task_counts.get(key, 0)
        task_counts[key] = cur_n + 1
        if cur_n >= done_n:
            remaining.append(t)
    return remaining


def plan_remaining_count(state) -> int:
    """供路由使用：计划中还有多少生成任务未完成。"""
    kps = state.get("knowledge_points", [])
    plan = state.get("question_plan", {})
    if not kps or not plan:
        return 0
    return len(_remaining_tasks(kps, plan, state.get("generated_questions", [])))


def _gen_from_plan(knowledge_points: list[dict], question_plan: dict,
                   done_questions: list[dict], batch_size: int = 20) -> list[dict]:
    """从知识点+出题计划直接生成新题。基于已完成题目追踪任务，避免索引偏移。"""
    import logging
    _log = logging.getLogger("langgraph_generator")

    remaining = _remaining_tasks(knowledge_points, question_plan, done_questions)[:batch_size]

    if not remaining:
        return []

    gen_func_map = GENERATORS

    def do_one(task):
        qtype, kp, difficulty = task
        gen_func = gen_func_map.get(qtype)
        if not gen_func:
            return None
        try:
            qs = gen_func(kp, difficulty, count=1)
            if qs:
                q = qs[0]
                q["id"] = uuid.uuid4().hex[:8]
                q["source"] = "langgraph_gen"
                q.setdefault("knowledge_tag", kp.get("title", ""))
                q["images"] = []
                return q
        except Exception as e:
            _log.warning(f"generator 失败 {kp.get('title', '?')[:30]}: {e}")
        return None

    new_questions = []
    with ThreadPoolExecutor(max_workers=min(10, len(remaining))) as ex:
        futures = {ex.submit(do_one, t): t for t in remaining}
        for f in as_completed(futures):
            try:
                q = f.result()
                if q:
                    new_questions.append(q)
            except Exception as e:
                _log.warning(f"generator future 失败: {e}")

    return new_questions


def question_generator_node(state: QuestionerState) -> dict:
    # 判断模式：processed_materials 中有带 options 的结构化题目 → 改写模式
    materials = state.get("processed_materials", [])
    is_rewrite = materials and all(isinstance(m, dict) and "options" in m for m in materials[:3])

    if is_rewrite:
        # === 改写模式 ===
        all_pending = state.get("pending_questions", [])
        if not all_pending:
            all_pending = materials

        done_count = len(state.get("generated_questions", []))
        remaining = all_pending[done_count:]

        if not remaining:
            return {"history": ["generator: 改写全部完成"], "generated_questions": [],
                    "pending_questions": all_pending}

        batch_size = 10
        batch = remaining[:batch_size]

        new_questions = []
        with ThreadPoolExecutor(max_workers=10) as ex:
            futures = {ex.submit(_rewrite_one, q): q for q in batch}
            for f in as_completed(futures):
                try:
                    q = f.result()
                    if q:
                        new_questions.append(q)
                except:
                    pass

        return {
            "generated_questions": new_questions,
            "pending_questions": all_pending,
            "history": [f"generator(rewrite): {done_count}+{len(new_questions)} 题, 剩余 {len(all_pending)-done_count-len(new_questions)}"],
        }

    else:
        # === 知识点出题模式 ===
        knowledge_points = state.get("knowledge_points", [])
        question_plan = state.get("question_plan", {})

        # ★ 重生成模式：pending_questions 中有带 _regenerate_hint 的题
        pending = state.get("pending_questions", [])
        reviews = state.get("review_results", [])
        if pending and reviews:
            return _retry_failed(pending, knowledge_points)

        if not knowledge_points or not question_plan:
            return {"history": ["generator: 缺少知识点或出题计划"], "generated_questions": []}

        # 计算总计划题数
        total_planned = question_plan.get("total", 0)
        if not total_planned:
            total_planned = sum(
                spec.get("count", 0) if isinstance(spec, dict) else spec
                for qtype, spec in question_plan.items() if qtype != "total"
            )

        done_qs = state.get("generated_questions", [])

        # ★ 完成判断基于剩余任务（按题型×知识点追踪），不能用 len(done_qs)>=total：
        # 评审不过的原题+重生成新题双计会让总数虚高，饿死计划末尾的题型
        remaining_n = len(_remaining_tasks(knowledge_points, question_plan, done_qs))
        if remaining_n <= 0:
            return {"history": ["generator: 全部生成完成"], "generated_questions": [],
                    "pending_questions": state.get("pending_questions", [])}

        batch_size = min(20, remaining_n)
        new_questions = _gen_from_plan(knowledge_points, question_plan, done_qs, batch_size)

        history_msg = f"generator(kp): {len(done_qs)}+{len(new_questions)} 题, 计划 {total_planned}, 剩余任务 {remaining_n - len(new_questions)}"

        return {
            "generated_questions": new_questions,
            "pending_questions": state.get("pending_questions", []),
            "history": [history_msg],
        }
