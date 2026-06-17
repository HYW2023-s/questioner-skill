"""管线去重：在 storage 入库后自动对新题目做增量去重。
复用 dedup_checker.py 的核心函数：三层漏斗（分组→Embedding预筛→LLM终判）。
操作 featured_questions 表，物理删除重复题。
"""
import json
import time
import sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.dedup_checker import (
    _compute_embeddings, compare_pair, delete_duplicate,
    _get_stem, _quick_filter, _cosine_sim,
    EMBED_SIM_THRESHOLD, AUTO_MARK_THRESHOLD, MAX_PARALLEL,
)
from database import get_connection
from logger import get_logger

log = get_logger("pipeline_dedup")


def dedup_new_questions(new_questions: list[dict], batch_id: str = "") -> dict:
    """对本次新生成的题目做增量去重（对比全库已有题目），物理删除重复题。"""
    if not new_questions:
        return {"new_checked": 0, "duplicates_found": 0, "marked": 0}

    log.info(f"去重开始: {len(new_questions)} 道新题")

    # 标准化字段名
    for q in new_questions:
        if "question_type" not in q:
            q["question_type"] = q.get("type", "")
        if "quality_score" not in q:
            q["quality_score"] = q.get("quality_score", 0)
        if "knowledge_tag" not in q:
            q["knowledge_tag"] = q.get("knowledge_tag", "")
        if "stem" not in q:
            q["stem"] = q.get("stem", "")

    # 加载全库已有题目（排除本次batch，用 knowledge_tag 分组）
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # 新题涉及的知识标签
            new_tags = list({q.get("knowledge_tag", "") for q in new_questions if q.get("knowledge_tag")})
            conditions = ["quality_pass = 1"]
            params = []
            if batch_id:
                conditions.append("batch_id != %s")
                params.append(batch_id)

            if new_tags:
                placeholders = ",".join(["%s"] * len(new_tags))
                conditions.append(f"knowledge_tag IN ({placeholders})")
                params.extend(new_tags)

            where = " WHERE " + " AND ".join(conditions)
            cur.execute(
                f"SELECT id, batch_id, question_type, difficulty, subject, "
                f"stem, answer_text, quality_score, knowledge_tag "
                f"FROM featured_questions{where} ORDER BY quality_score DESC",
                params,
            )
            existing = []
            for r in cur.fetchall():
                existing.append({
                    "id": r[0], "batch_id": r[1], "question_type": r[2],
                    "difficulty": r[3], "subject": r[4] or "",
                    "stem": r[5] or "", "answer_text": r[6] or "",
                    "quality_score": float(r[7]) if r[7] else 0,
                    "knowledge_tag": r[8] or "",
                })
    finally:
        conn.close()

    if not existing:
        log.info("去重: 无已有题目可比对")
        return {"new_checked": len(new_questions), "duplicates_found": 0, "marked": 0}

    log.info(f"去重: {len(new_questions)} 新题 vs {len(existing)} 已有题")

    # 层1：用 knowledge_tag 分组
    def group_key(q):
        tag = (q.get("knowledge_tag") or "").strip()
        return (q.get("question_type", q.get("type", "")), tag if tag else "__no_tag__")

    groups = defaultdict(list)
    for q in existing:
        groups[group_key(q)].append(q)

    # 层2：计算 Embedding
    all_questions = {q["id"]: q for q in existing + new_questions if q.get("id")}
    embeddings = _compute_embeddings(list(all_questions.values()))

    # 层3：Embedding 预筛
    pairs_llm = []
    skipped_text = 0
    skipped_embed = 0
    auto_deleted = 0

    for qa in new_questions:
        emb_a = embeddings.get(qa.get("id", ""))
        if emb_a is None:
            continue
        candidates = groups.get(group_key(qa), [])
        for qb in candidates:
            if qa.get("id") == qb.get("id"):
                continue

            if _quick_filter(qa, qb):
                skipped_text += 1
                continue

            emb_b = embeddings.get(qb.get("id", ""))
            if emb_b is None:
                continue

            sim = _cosine_sim(emb_a, emb_b)

            if sim >= AUTO_MARK_THRESHOLD:
                score_a = qa.get("quality_score", 0) or 0
                score_b = qb.get("quality_score", 0) or 0
                loser = qb if score_a >= score_b else qa
                delete_duplicate(loser["id"])
                auto_deleted += 1
                continue

            if sim >= EMBED_SIM_THRESHOLD:
                pairs_llm.append((qa, qb, sim))
            else:
                skipped_embed += 1

    log.info(f"去重预筛: 文本跳过 {skipped_text}, Embed跳过 {skipped_embed}, "
             f"自动删除 {auto_deleted}, 送LLM {len(pairs_llm)} 对")

    # 层4：LLM 终判
    if not pairs_llm:
        return {"new_checked": len(new_questions), "duplicates_found": auto_deleted,
                "marked": auto_deleted, "embed_skipped": skipped_embed}

    checked = 0
    duplicates_found = auto_deleted
    duplicated_ids = set()

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as executor:
        futures = {}
        for qa, qb, sim in pairs_llm:
            if qa.get("id") in duplicated_ids or qb.get("id") in duplicated_ids:
                continue
            future = executor.submit(compare_pair, qa, qb)
            futures[future] = (qa, qb, sim)

        for future in as_completed(futures):
            qa, qb, sim = futures[future]
            checked += 1

            try:
                result = future.result()
            except Exception:
                continue

            if result and result.get("is_duplicate"):
                duplicates_found += 1
                score_a = qa.get("quality_score", 0) or 0
                score_b = qb.get("quality_score", 0) or 0
                loser = qb if score_a >= score_b else qa
                delete_duplicate(loser["id"])
                duplicated_ids.add(loser["id"])

    log.info(f"去重完成: 新题{len(new_questions)}, 文本跳过{skipped_text}, "
             f"Embed跳过{skipped_embed}, 自动{auto_deleted}, LLM比对{checked}, "
             f"发现重复{duplicates_found}")

    return {
        "new_checked": len(new_questions),
        "text_skipped": skipped_text,
        "embed_skipped": skipped_embed,
        "auto_marked": auto_deleted,
        "llm_pairs": checked,
        "duplicates_found": duplicates_found,
        "marked": duplicates_found,
    }
