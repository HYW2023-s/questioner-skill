"""存储 Agent：将合格题目写入 MySQL 和 JSON 文件。"""
import json
import uuid
import os
from datetime import datetime
from database import get_connection
from config.settings import BATCHES_DIR


def create_batch(name: str, source_type: str, question_plan: dict) -> str:
    """创建新批次，返回 batch_id。"""
    batch_id = uuid.uuid4().hex[:12]
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO batches (id, name, source_type, question_plan, status) "
                "VALUES (%s, %s, %s, %s, 'processing')",
                (batch_id, name, source_type, json.dumps(question_plan)),
            )
        conn.commit()
    finally:
        conn.close()

    # 创建 JSON 存储目录
    batch_dir = BATCHES_DIR / batch_id
    for qtype in ["single_choice", "multi_choice", "fill_blank",
                   "true_false", "matching", "simulation"]:
        os.makedirs(batch_dir / qtype, exist_ok=True)

    # 保存批次元信息
    meta = {
        "batch_id": batch_id,
        "name": name,
        "source_type": source_type,
        "question_plan": question_plan,
        "created_at": datetime.now().isoformat(),
    }
    with open(batch_dir / "batch_meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return batch_id


def save_question(batch_id: str, question: dict) -> str:
    """保存单道题目到 MySQL 和 JSON 文件。返回 question_id。"""
    # 确保 ID 唯一
    qid = question.get("id", "")
    if not qid or len(qid) < 8:
        qid = uuid.uuid4().hex[:8]
        question["id"] = qid

    qtype = question["type"]
    difficulty = question["difficulty"]
    subject = question.get("subject", "")
    source = question.get("source", "")[:255]
    quality_score = question.get("quality_score")
    # 有评分 → 0.6 以上通过；无评分 → 默认通过
    if quality_score is not None:
        quality_pass = 1 if quality_score >= 0.6 else 0
    else:
        quality_pass = 1
    retry_count = question.get("retry_count", 0)
    knowledge_tag = question.get("knowledge_tag", "")[:100]
    difficulty_tier = question.get("difficulty_tier")
    curriculum_theme = question.get("curriculum_theme", "")[:20]

    # 提取图片路径（images 可能是 URL 列表）
    image_urls = question.get("images", [])
    images_json = json.dumps(image_urls) if image_urls else None

    # 判断题答案格式规范化（自动修复中文/JSON格式）
    if question.get("type") == "true_false":
        _normalize_true_false_answer(question)

    # 提取独立列：题干、选项、答案、解释
    stem = _extract_stem(question)
    options_text = _extract_options(question)
    # ★ 调用方显式提供 answer_text 时优先使用（哲学管线等传 answer_text 而非 answer，
    # 此前被忽略导致哲学题答案全部存成 "{}"）
    # answer_text 列是 varchar(500)，超长会整题入库失败（essay/simulation 常见）
    explicit_answer = question.get("answer_text")
    answer_text = (explicit_answer if isinstance(explicit_answer, str) and explicit_answer.strip()
                   else _extract_answer(question))[:500]
    explanation_text = (
        question.get("explanation") or
        question.get("content", {}).get("explanation", "")
    )[:2000]

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # 防止 ID 冲突：最多重试3次（★ 必须查插入的目标表 featured_questions，
            # 此前查 questions 表——本地 questions 已清空，检查形同虚设）
            for _ in range(3):
                cur.execute("SELECT id FROM featured_questions WHERE id = %s", (qid,))
                if not cur.fetchone():
                    break
                qid = uuid.uuid4().hex[:8]
                question["id"] = qid

            cur.execute(
                """INSERT INTO featured_questions
                   (id, batch_id, question_type, difficulty, subject,
                    stem, options_text, answer_text, explanation_text, source,
                    content, images, quality_score, quality_pass, retry_count,
                    knowledge_tag, difficulty_tier, curriculum_theme)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (qid, batch_id, qtype, difficulty, subject,
                 stem, options_text, answer_text, explanation_text, source,
                 json.dumps(question), images_json,
                 quality_score, quality_pass, retry_count,
                 knowledge_tag, difficulty_tier, curriculum_theme),
            )
        conn.commit()
    finally:
        conn.close()

    # 保存 JSON 文件
    batch_dir = BATCHES_DIR / batch_id / qtype
    batch_dir.mkdir(parents=True, exist_ok=True)
    file_path = batch_dir / f"q_{qid}.json"
    with open(file_path, "w") as f:
        json.dump(question, f, ensure_ascii=False, indent=2)

    return qid


def save_questions_batch(batch_id: str, questions: list[dict]) -> list[str]:
    """批量保存题目。"""
    ids = []
    for q in questions:
        qid = save_question(batch_id, q)
        ids.append(qid)
    return ids


def finalize_batch(batch_id: str, total: int, passed: int):
    """标记批次完成。"""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE batches SET status='completed', total_questions=%s, "
                "passed_questions=%s WHERE id=%s",
                (total, passed, batch_id),
            )
        conn.commit()
    finally:
        conn.close()


def query_questions(batch_id: str = None, question_type: str = None,
                    difficulty: str = None) -> list[dict]:
    """查询题目。"""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            conditions = []
            params = []
            if batch_id:
                conditions.append("batch_id = %s")
                params.append(batch_id)
            if question_type:
                conditions.append("question_type = %s")
                params.append(question_type)
            if difficulty:
                conditions.append("difficulty = %s")
                params.append(difficulty)
            where = " WHERE " + " AND ".join(conditions) if conditions else ""
            cur.execute(f"SELECT id, batch_id, question_type, difficulty, subject, "
                        f"stem, options_text, answer_text, explanation_text, source, "
                        f"content, quality_score, quality_pass FROM questions{where}",
                        params)
            rows = cur.fetchall()
            return [
                {
                    "id": r[0], "batch_id": r[1], "question_type": r[2],
                    "difficulty": r[3], "subject": r[4],
                    "stem": r[5], "options_text": r[6],
                    "answer_text": r[7], "explanation_text": r[8],
                    "source": r[9],
                    "content": json.loads(r[10]) if isinstance(r[10], str) else r[10],
                    "quality_score": r[11], "quality_pass": r[12],
                }
                for r in rows
            ]
    finally:
        conn.close()


def list_batches() -> list[dict]:
    """列出所有批次。"""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, name, source_type, total_questions, passed_questions, "
                "status, created_at FROM batches ORDER BY created_at DESC"
            )
            rows = cur.fetchall()
            return [
                {"id": r[0], "name": r[1], "source_type": r[2],
                 "total_questions": r[3], "passed_questions": r[4],
                 "status": r[5], "created_at": str(r[6])}
                for r in rows
            ]
    finally:
        conn.close()


def _extract_stem(question: dict) -> str:
    """从题目 JSON 中提取题干文本。兼容所有题型。"""
    content = question.get("content", {})
    stem = content.get("stem", "")
    if not stem:
        # 仿真题/问答题的题干可能在 background 或 sub_questions 中
        stem = content.get("background", "")
    if not stem:
        sub_qs = content.get("sub_questions", [])
        if sub_qs:
            stem = "；".join(str(s) for s in sub_qs)
    if not stem:
        stem = question.get("subject", "")
    return stem[:2000]


def _extract_options(question: dict) -> str | None:
    """从题目 JSON 中提取选项文本。仅选择题有效。"""
    content = question.get("content", {})
    options = content.get("options", [])
    if not options:
        return None
    return "\n".join(
        f"{opt.get('label', '')}. {opt.get('text', '')}"
        for opt in options
    )


def _normalize_true_false_answer(question: dict) -> dict | None:
    """判断题答案规范化：将中文/JSON对象统一转为 True/False 布尔值。
    返回修改后的 question dict 或 None（无需修改时）。"""
    if question.get("type") != "true_false":
        return None

    answer = question.get("answer")
    changed = False

    # 情况1：字符串 "True"/"False" → 布尔
    if isinstance(answer, str):
        if answer.strip() in ("True", "true"):
            question["answer"] = True
            changed = True
        elif answer.strip() in ("False", "false"):
            question["answer"] = False
            changed = True
        elif answer.strip() in ("对", "正确"):
            question["answer"] = True
            changed = True
        elif answer.strip() in ("错", "错误"):
            question["answer"] = False
            changed = True

    # 情况2：字典 {"correct": true/false} → 布尔
    elif isinstance(answer, dict):
        if "correct" in answer:
            question["answer"] = bool(answer["correct"])
            changed = True
        elif answer == {}:
            # 空对象默认 False
            question["answer"] = False
            changed = True

    # 情况3：已经是布尔值 → OK
    elif isinstance(answer, bool):
        return None  # 已经正确，无需修改

    return question if changed else None


def _extract_answer(question: dict) -> str:
    """从题目 JSON 中提取答案摘要。"""
    answer = question.get("answer", {})

    # 判断题：统一转为 True/False 字符串
    if question.get("type") == "true_false":
        if isinstance(answer, bool):
            return "True" if answer else "False"
        if isinstance(answer, dict) and "correct" in answer:
            return "True" if answer["correct"] else "False"
        if isinstance(answer, str):
            stripped = answer.strip()
            if stripped in ("True", "true", "对", "正确"):
                return "True"
            if stripped in ("False", "false", "错", "错误"):
                return "False"
            return stripped
        return str(answer)

    # 单选题：correct
    if "correct" in answer:
        val = answer["correct"]
        if isinstance(val, list):
            return "、".join(str(v) for v in val)
        return str(val)
    # 填空题：blanks
    if "blanks" in answer:
        blanks = answer["blanks"]
        return "；".join(str(b) for b in blanks)
    # 连线题：matches
    if "matches" in answer:
        matches = answer["matches"]
        return "；".join(
            f"({m.get('left', '?')},{m.get('right', '?')})" for m in matches
        )
    # 模仿题：output_matrix 或 steps
    if "output_matrix" in answer:
        return str(answer["output_matrix"])
    if "steps" in answer:
        return "；".join(str(s) for s in answer["steps"])
    return json.dumps(answer, ensure_ascii=False)[:500]
