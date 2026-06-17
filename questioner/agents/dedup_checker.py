"""题目去重 Agent：Embedding 预筛 + LLM 精确判重。

策略（三层漏斗）：
1. 分组过滤：同 (题型, knowledge_tag) 内才比对 → 缩小范围
2. Embedding 预筛：阿里百炼 text-embedding-v4 余弦相似度 < 0.88 跳过 → 再缩
3. LLM 终判：仅高相似度 pair 送 LLM 做 1-5 级判断 → 精准
4. 保留 quality_score 更高的，物理删除低的
5. 操作 featured_questions 表
"""
import json
import os
import sys
import time
import re
import numpy as np
from datetime import datetime
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeout
from pathlib import Path
from openai import OpenAI
from llm_client import chat
from database import get_connection
from config.settings import DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL

BASE_DIR = Path(__file__).parent.parent
CHECKPOINT_FILE = BASE_DIR / "data" / "dedup_checkpoint.json"
MAX_PARALLEL = 16  # 并发 LLM 调用数
EMBED_BATCH_SIZE = 10  # 阿里百炼 API 批量上限
LLM_TIMEOUT = 30  # 单次 LLM 调用超时秒数

# Embedding 阈值
EMBED_SIM_THRESHOLD = 0.65   # ★★★极限：cos > 0.65 送 LLM
AUTO_MARK_THRESHOLD = 0.75   # ★★★极限：cos >= 0.75 直接删除
TEXT_OVERLAP_MIN = 0.30      # 关键词重叠 < 30% → 跳过

_embed_client = None


def _get_embed_client():
    global _embed_client
    if _embed_client is None:
        _embed_client = OpenAI(api_key=DASHSCOPE_API_KEY, base_url=DASHSCOPE_BASE_URL)
    return _embed_client


DEDUP_SYSTEM = """你是题目去重专家。判断两道题目是否构成"实质性重复"。

5级标准：
1级 — 完全不同：考察不同知识点，不同场景
2级 — 略有交集：同属一个知识领域，但场景/角度/参数完全不同（不算重复）
3级 — 部分相似：考察同一概念，但场景不同或考察角度不同（不算重复）
4级 — 高度雷同：场景相似，核心答案相同，仅表述微调（算重复）
5级 — 完全重复：题干和答案几乎一字不差（算重复）

关键原则：
- 同一知识点同一场景同角度 → 4级，算重复
- 同一知识点不同场景 → 2级，不算重复
- 同一知识点不同参数计算 → 2级，不算重复
- 题干完全相同只换人名 → 4级，算重复
- 一道考概念一道考计算 → 2级，不算重复
- 小学题（primary）同知识点同场景"换个说法" → 4级，算重复
- ★ 严格模式：有疑问倾向于 4 级（宁可误删不可漏过，可回滚）
- 不确定时倾向于更低级别（宁可漏过不可误删）

输出 JSON：{"similarity":1-5,"reason":"简短理由","is_duplicate":true/false}
is_duplicate 仅在 similarity >= 4 时为 true。"""


def compare_pair(qa: dict, qb: dict) -> dict | None:
    """LLM 精确对比两道题目。不使用 json_mode，手动解析 JSON。"""
    stem_a = _get_stem(qa)
    stem_b = _get_stem(qb)
    if not stem_a or not stem_b:
        return None
    if stem_a.strip() == stem_b.strip():
        return {"similarity": 5, "reason": "题干完全相同", "is_duplicate": True}

    answer_a = _get_answer(qa)[:200]
    answer_b = _get_answer(qb)[:200]

    user_msg = f"""题目A [{qa.get('question_type','')}][{qa.get('difficulty','')}]
知识点：{qa.get('subject','')}
题干：{stem_a[:600]}
答案：{answer_a}

题目B [{qb.get('question_type','')}][{qb.get('difficulty','')}]
知识点：{qb.get('subject','')}
题干：{stem_b[:600]}
答案：{answer_b}"""

    for attempt in range(3):
        try:
            response = chat(
                [
                    {"role": "system", "content": DEDUP_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1, max_tokens=200, json_mode=False,
            )
            # 手动提取 JSON
            result = _extract_json(response)
            if result:
                result.setdefault("similarity", 1)
                result.setdefault("is_duplicate", result.get("similarity", 1) >= 4)
                result.setdefault("reason", "")
                return result
        except Exception:
            time.sleep(0.5)
    return None


def _extract_json(text: str) -> dict | None:
    """从 LLM 返回文本中提取 JSON 对象。"""
    if not text:
        return None
    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 尝试提取 {...} 块
    m = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def _get_stem(q: dict) -> str:
    """优先用 stem 字段，fallback 到 content.stem 或 subject"""
    stem = q.get("stem", "")
    if stem and len(stem.strip()) >= 5:
        return str(stem)[:600]
    content = q.get("content", {})
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            content = {}
    if isinstance(content, dict):
        stem = content.get("stem", "")
        if stem and len(stem.strip()) >= 5:
            return str(stem)[:600]
    return (q.get("subject", "") or "")[:600]


def _get_answer(q: dict) -> str:
    """获取答案文本"""
    ans = q.get("answer_text", "")
    if not ans:
        ans = q.get("answer", "")
    if isinstance(ans, dict):
        return json.dumps(ans, ensure_ascii=False, default=str)
    return str(ans) if ans else ""


def load_questions_from_db(batch_id: str = None, new_only: bool = False) -> list[dict]:
    """从 featured_questions 表加载题目"""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            conditions = ["quality_pass = 1"]
            params = []
            if batch_id:
                conditions.append("batch_id = %s")
                params.append(batch_id)
            if new_only:
                conditions.append("created_at >= DATE_SUB(NOW(), INTERVAL 24 HOUR)")
            where = " WHERE " + " AND ".join(conditions)
            cur.execute(
                f"SELECT id, batch_id, question_type, difficulty, subject, "
                f"stem, answer_text, quality_score, knowledge_tag "
                f"FROM featured_questions{where} ORDER BY quality_score DESC",
                params,
            )
            return [
                {
                    "id": r[0], "batch_id": r[1], "question_type": r[2],
                    "difficulty": r[3], "subject": r[4] or "",
                    "stem": r[5] or "", "answer_text": r[6] or "",
                    "quality_score": float(r[7]) if r[7] else 0,
                    "knowledge_tag": r[8] or "",
                }
                for r in cur.fetchall()
            ]
    finally:
        conn.close()


def delete_duplicate(question_id: str):
    """物理删除重复题目"""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM featured_questions WHERE id = %s", (question_id,))
        conn.commit()
    finally:
        conn.close()


def _load_embeddings_from_db(question_ids: list[str]) -> dict[str, np.ndarray]:
    """从 MySQL 读取已有向量。"""
    if not question_ids:
        return {}
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # 分批查询避免占位符过多
            result = {}
            for i in range(0, len(question_ids), 500):
                batch = question_ids[i:i + 500]
                placeholders = ",".join(["%s"] * len(batch))
                cur.execute(
                    f"SELECT question_id, embedding FROM question_embeddings "
                    f"WHERE question_id IN ({placeholders})",
                    batch,
                )
                for qid, blob in cur.fetchall():
                    result[qid] = np.frombuffer(blob, dtype=np.float32)
            return result
    finally:
        conn.close()


def _save_embeddings_to_db(embeddings: dict[str, np.ndarray]):
    """批量保存向量到 MySQL。"""
    if not embeddings:
        return
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            for qid, emb in embeddings.items():
                cur.execute(
                    "INSERT INTO question_embeddings (question_id, embedding) "
                    "VALUES (%s, %s) ON DUPLICATE KEY UPDATE embedding = VALUES(embedding)",
                    (qid, emb.astype(np.float32).tobytes()),
                )
        conn.commit()
    finally:
        conn.close()


def _compute_embeddings(questions: list[dict]) -> dict[str, np.ndarray]:
    """计算所有题目的 text-embedding-v4 向量，MySQL 持久化。"""
    all_ids = [q["id"] for q in questions]
    cached = _load_embeddings_from_db(all_ids)
    cached_ids = set(cached.keys())

    new_questions = [q for q in questions if q["id"] not in cached_ids]
    if not new_questions:
        print(f"   Embedding: {len(questions)} 题全部命中缓存", flush=True)
        return cached

    print(f"   Embedding: {len(new_questions)} 题新增, "
          f"{len(cached_ids)} 题缓存 ...", flush=True)

    client = _get_embed_client()
    new_embeddings = {}

    for i in range(0, len(new_questions), EMBED_BATCH_SIZE):
        batch_qs = new_questions[i:i + EMBED_BATCH_SIZE]
        batch_stems = [_get_stem(q)[:500] for q in batch_qs]
        for attempt in range(3):
            try:
                resp = client.embeddings.create(
                    model="text-embedding-v4",
                    input=batch_stems,
                    dimensions=1024,
                )
                for q, d in zip(batch_qs, resp.data):
                    emb = np.array(d.embedding, dtype=np.float32)
                    new_embeddings[q["id"]] = emb
                    cached[q["id"]] = emb
                break
            except Exception:
                if attempt < 2:
                    time.sleep(1)
        if (i // EMBED_BATCH_SIZE + 1) % 50 == 0:
            print(f"   Embedding 进度: {min(i+EMBED_BATCH_SIZE, len(new_questions))}/{len(new_questions)}", flush=True)

    _save_embeddings_to_db(new_embeddings)
    print(f"   Embedding 完成: {len(new_embeddings)} 条已保存到 MySQL", flush=True)
    return cached


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度。"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def _quick_filter(qa: dict, qb: dict) -> bool:
    """文本预过滤：关键词重叠 < 30% → True（跳过）"""
    stem_a = _get_stem(qa).lower()
    stem_b = _get_stem(qb).lower()
    if len(stem_a) < 10 or len(stem_b) < 10:
        return False

    def tokens(s):
        cn = set(re.findall(r'[一-鿿]{2,4}', s))
        en = set(w.lower() for w in re.findall(r'[a-zA-Z]+', s) if len(w) > 1)
        return cn | en

    toks_a = tokens(stem_a)
    toks_b = tokens(stem_b)
    if not toks_a or not toks_b:
        return False

    overlap = len(toks_a & toks_b)
    total = min(len(toks_a), len(toks_b))
    return overlap / max(total, 1) < TEXT_OVERLAP_MIN


def run_dedup(new_only: bool = True):
    """对 featured_questions 表去重。

    Args:
        new_only: True=仅去重新题（过去12小时内入库）vs 全库
    """
    print("=" * 60, flush=True)
    mode = "新题去重" if new_only else "全量去重"
    print(f"嵌入去重检查（Embedding + LLM 三层漏斗）— {mode}", flush=True)
    print(f"阈值: AUTO={AUTO_MARK_THRESHOLD}, LLM={EMBED_SIM_THRESHOLD}", flush=True)
    print("=" * 60, flush=True)

    if new_only:
        # 新题 vs 全库：加载新题作为待查，全库作为比对池
        new_qs = load_questions_from_db(new_only=True)
        all_qs = load_questions_from_db(new_only=False)
        new_ids = {q["id"] for q in new_qs}
        print(f"新题: {len(new_qs)} 题, 全库: {len(all_qs)} 题", flush=True)

        # 合并：Embedding 计算所有题，但只在新题之间和新题vs旧题中删除新题
        questions = all_qs  # Embedding 需要全库
    else:
        questions = load_questions_from_db()
        new_ids = set()
        if not questions:
            print("✅ 无题目", flush=True)
            return
        print(f"题目: {len(questions)} 题", flush=True)

    # === 层1：用 knowledge_tag 分组，仅组内比对 ===
    def group_key(q):
        tag = (q.get("knowledge_tag") or "").strip()
        return (q["question_type"], tag if tag else "__no_tag__")

    groups = defaultdict(list)
    for q in questions:
        groups[group_key(q)].append(q)
    print(f"分组: {len(groups)} 组", flush=True)

    # === 层2：计算 Embedding ===
    embeddings = _compute_embeddings(questions)

    # === 层3：Embedding 预筛 ===
    pairs_llm = []
    skipped_text = 0
    skipped_embed = 0
    auto_deleted = 0
    ids_set = {q["id"] for q in questions}

    for qa in questions:
        emb_a = embeddings.get(qa["id"])
        if emb_a is None:
            continue
        candidates = groups.get(group_key(qa), [])
        for qb in candidates:
            if qa["id"] == qb["id"]:
                continue
            if qb["id"] in ids_set and qa["id"] <= qb["id"]:
                continue  # 避免重复比对

            if _quick_filter(qa, qb):
                skipped_text += 1
                continue

            emb_b = embeddings.get(qb["id"])
            if emb_b is None:
                continue

            sim = _cosine_sim(emb_a, emb_b)

            if sim >= AUTO_MARK_THRESHOLD:
                score_a = qa.get("quality_score", 0) or 0
                score_b = qb.get("quality_score", 0) or 0
                loser = qb if score_a >= score_b else qa
                # ★ 只删新题
                if new_ids and loser["id"] not in new_ids:
                    loser = qa if loser["id"] == qb["id"] else qb
                    if loser["id"] not in new_ids:
                        continue  # 两个都是旧题，跳过
                delete_duplicate(loser["id"])
                ids_set.discard(loser["id"])
                auto_deleted += 1
                continue

            if sim >= EMBED_SIM_THRESHOLD:
                pairs_llm.append((qa, qb, sim))
            else:
                skipped_embed += 1

    print(f"文本预跳过: {skipped_text}", flush=True)
    print(f"Embedding预跳过: {skipped_embed}", flush=True)
    print(f"自动删除(cos>={AUTO_MARK_THRESHOLD}): {auto_deleted}", flush=True)
    print(f"送LLM终判: {len(pairs_llm)} 对", flush=True)

    # === 层4：LLM 终判 ===
    if not pairs_llm:
        print("✅ 无需LLM比对", flush=True)
        _print_stats()
        return

    checked = 0
    deleted = auto_deleted
    duplicated_ids = set()

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as executor:
        futures = {}
        for qa, qb, sim in pairs_llm:
            if qa["id"] in duplicated_ids or qb["id"] in duplicated_ids:
                continue
            future = executor.submit(compare_pair, qa, qb)
            futures[future] = (qa, qb, sim)

        for future in as_completed(futures):
            qa, qb, sim = futures[future]
            checked += 1

            try:
                result = future.result(timeout=LLM_TIMEOUT)
            except (Exception, FutureTimeout):
                continue

            if result and result.get("is_duplicate"):
                score_a = qa.get("quality_score", 0) or 0
                score_b = qb.get("quality_score", 0) or 0
                loser = qb if score_a >= score_b else qa
                # ★ 只删新题
                if new_ids and loser["id"] not in new_ids:
                    loser = qa if loser["id"] == qb["id"] else qb
                    if loser["id"] not in new_ids:
                        continue  # 两个都是旧题，跳过

                delete_duplicate(loser["id"])
                deleted += 1
                duplicated_ids.add(loser["id"])

                print(f"  #{deleted}: [{qa['question_type']}] {qa.get('subject','?')[:25]} "
                      f"vs [{qb['question_type']}] {qb.get('subject','?')[:25]} "
                      f"cos={sim:.3f} LLM_{result['similarity']}级 删{loser['id'][:8]}", flush=True)

            if checked % 200 == 0:
                print(f"  进度: {checked}/{len(pairs_llm)} ({checked*100//len(pairs_llm)}%)", flush=True)

    print(f"\nLLM比对: {checked} 对, 删除: {deleted - auto_deleted} 条", flush=True)
    print(f"总计删除: {deleted} 条", flush=True)
    _print_stats()


def _print_stats():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM featured_questions")
            total = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM featured_questions WHERE quality_pass=1")
            qp1 = cur.fetchone()[0]
            print(f"\nfeatured_questions: 总{total}, quality_pass=1={qp1}", flush=True)
    finally:
        conn.close()


if __name__ == "__main__":
    sys.path.insert(0, str(BASE_DIR))
    run_dedup()
