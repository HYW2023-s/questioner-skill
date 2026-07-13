"""哲学思辨出题管线 — Graph E。Python 直连模式（类似 Graph B）。"""
import time, json, re
from logger import get_logger
from workflow_logger import WorkflowLogger
from database import get_connection

log = get_logger("philosophy_pipeline")

PHILOSOPHY_ANSWER_TEMPLATE = """【评分维度】
观点立意（20%）：是否表达独立观点，有无独立思考
逻辑论证（40%）：条理清晰度、论据支撑度、辩证角度
内容深度（25%）：是否多角度分析、是否触及哲学内涵
语言表达（15%）：字数达标、语句通顺度

【阅卷对标】
优秀：多角度辩证分析，论据贴合AI场景，逻辑完整
良好：单一角度论证，有简单论据，逻辑基本通顺
合格：有观点无具体论据，逻辑零散
不合格：偏离题意，无逻辑"""


def parse_topic_tree(md_path: str) -> list[dict]:
    """解析话题树 MD 文件，提取三级话题列表。

    格式：
    ### 1.1 悖论与逻辑矛盾
    1. AI 如何辅助人类推演逻辑悖论
    2. 悖论思维对 AI 算法设计的启示

    Returns:
        [{title: "AI 如何...", category: "AI与逻辑/高阶思维", subcategory: "悖论与逻辑矛盾"}, ...]
    """
    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()

    topics = []
    current_top = None  # 一级
    current_sub = None  # 二级

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue

        # 一级（也匹配"## 话题树"类无编号标题）
        m = re.match(r'^##\s+([一二三四五六七八九十].*?[：:]\s*.+)$', line)
        if not m:
            m = re.match(r'^##\s+话题树$', line)
        if m:
            current_top = m.group(1).strip() if m.lastindex else "AI使用规范与安全"
            continue

        # 二级：### xxx 或 ### N-(N) xxx
        m = re.match(r'^###\s+(.+)$', line)
        if m and not re.match(r'^#{1,2}\s', line):
            current_sub = m.group(1).strip()
            continue

        # 三级：N. xxx 或 #### N.N xxx 下的 N. xxx
        m = re.match(r'^\d+\.\s+(.+)$', line)
        if not m:
            # 也匹配 #### 标题作为二级
            m = re.match(r'^####\s+\d+\.\d+\s+(.+)$', line)
            if m:
                current_sub = m.group(1).strip()
                continue
        if m and current_top and current_sub:
            topics.append({
                "title": m.group(1).strip(),
                "category": current_top,
                "subcategory": current_sub,
            })

    return topics


def run_philosophy_pipeline(md_path: str) -> dict:
    """执行哲学思辨出题管线。

    Args:
        md_path: 话题树 MD 文件路径

    Returns:
        state-like dict
    """
    from agents.philosophy_generator import generate_batch
    from agents.philosophy_reviewer import review_philosophy_questions, retry_failed
    from agents.storage import create_batch, save_question, finalize_batch
    from agents.pipeline_dedup import dedup_new_questions

    t0 = time.time()
    log.info("哲学思辨管线启动", path=md_path)

    # 1. 解析话题树
    topics = parse_topic_tree(md_path)
    log.info(f"解析话题树: {len(topics)} 个三级话题")
    print(f"\n{'='*60}")
    print(f"哲学思辨出题管线")
    print(f"{'='*60}")
    print(f"三级话题数: {len(topics)}")
    print(f"预计题数: {len(topics) * 6}（每话题小/初/高各2题）")
    print(f"{'='*60}\n")

    # 2. 批量出题
    print(f"📝 开始出题...")
    all_questions = generate_batch(topics, concurrency=3)
    print(f"出题完成: {len(all_questions)} 题")
    log.info(f"出题: {len(all_questions)} 题")

    # 3. 审核
    print(f"\n🔍 开始审核...")
    reviews = review_philosophy_questions(all_questions)
    passed = [r for r in reviews if r.get("passed")]
    failed = [r for r in reviews if not r.get("passed")]
    print(f"审核结果: {len(passed)}/{len(reviews)} 通过, {len(failed)} 不通过")
    log.info(f"审核: {len(passed)}/{len(reviews)}通过")

    # 4. 重生成不通过的（最多 1 次）
    if failed:
        print(f"\n🔄 重生成 {len(failed)} 道不通过题...")
        regen = retry_failed(all_questions, reviews)
        if regen:
            # 替换不通过的题
            failed_ids = {r["question_id"] for r in failed}
            all_questions = [q for q in all_questions if q.get("id") not in failed_ids]
            all_questions.extend(regen)
            # 二审
            print(f"  二审 {len(regen)} 道重生成题...")
            re_reviews = review_philosophy_questions(regen)
            reviews = [r for r in reviews if r.get("passed")]
            reviews.extend(re_reviews)
            pass_rr = sum(1 for r in re_reviews if r.get("passed"))
            print(f"  二审通过: {pass_rr}/{len(re_reviews)}")

    # 5. 题目规整（修复空答案、创建目录等）
    print(f"\n📋 规整 {len(all_questions)} 题...")
    import os
    os.makedirs("data/batches/essay_question", exist_ok=True)

    for q in all_questions:
        ans = q.get("answer_text", "")
        if not ans or ans in ("{}", "[]", ""):
            q["answer_text"] = PHILOSOPHY_ANSWER_TEMPLATE
    print(f"  规整完成")

    # 6. 入库（无 MySQL 时降级为仅内存返回，由调用方导出）
    print(f"\n💾 入库 {len(all_questions)} 题...")
    try:
        batch_id = create_batch("哲学思辨", "knowledge_point", {"total": len(all_questions), "essay_question": len(all_questions)})
        db_available = True
    except Exception as e:
        batch_id = f"nodb_{time.strftime('%m%d%H%M%S')}"
        db_available = False
        print(f"  ⚠️ MySQL不可用({str(e)[:60]})，跳过入库，题目保留在内存")

    if not db_available:
        passed_ids = {r.get("question_id") for r in reviews if r.get("passed")}
        final_questions = [q for q in all_questions if q.get("id") in passed_ids]
        elapsed = round(time.time() - t0, 1)
        print(f"\n✅ 哲学思辨管线完成（未入库）: {len(final_questions)} 题, {elapsed}s")
        return {
            "generated_questions": final_questions,
            "review_results": reviews,
            "current_batch_id": batch_id,
            "history": [f"philosophy: {len(topics)}话题, {len(final_questions)}题（MySQL不可用未入库）, {elapsed}s"],
        }

    final_questions = []
    skip_count = 0
    for q in all_questions:
        review = next((r for r in reviews if r.get("question_id") == q.get("id")), None)
        if review and not review.get("passed"):
            skip_count += 1
            continue

        # 构造 save_question 期望的格式
        question_data = {
            "id": q.get("id", ""),
            "type": "essay_question",
            "difficulty": q.get("difficulty", "junior"),
            "subject": q.get("subject", ""),
            "stem": q.get("stem", ""),
            "answer_text": q.get("answer_text", ""),
            "explanation": q.get("explanation_text", ""),
            "options_text": None,
            "source": q.get("source", "philosophy_pipeline"),
            "images": [],
            "quality_score": float(review.get("score", 70)) if review else 70.0,
            "retry_count": q.get("retry_count", 0),
            "knowledge_tag": q.get("knowledge_tag", "")[:100],
            "curriculum_theme": "思辨问答",
            "difficulty_tier": q.get("difficulty_tier", 2),
            "content": {
                "stem": q.get("stem", ""),
                "thinking_level": q.get("thinking_level", ""),
                "question_angle": q.get("question_angle", ""),
            },
        }

        try:
            save_question(batch_id, question_data)
            q["batch_id"] = batch_id
            final_questions.append(q)
        except Exception as e:
            log.error(f"入库失败 {q.get('id')}: {e}")

    if skip_count > 0:
        print(f"  跳过了 {skip_count} 道不通过题")
    print(f"  入库: {len(final_questions)} 题")

    finalize_batch(batch_id, len(final_questions), len(final_questions))
    log.info(f"入库完成: {len(final_questions)} 题, batch={batch_id}")

    # 6. 去重
    if final_questions:
        print(f"\n🔎 去重...")
        try:
            dedup_result = dedup_new_questions(final_questions, batch_id)
            print(f"  检查: {dedup_result.get('new_checked', 0)} 题, "
                  f"发现重复: {dedup_result.get('duplicates_found', 0)}, "
                  f"标记: {dedup_result.get('marked', 0)} 条")
        except Exception as e:
            log.error(f"去重失败: {e}")

    elapsed = round(time.time() - t0, 1)
    print(f"\n{'='*60}")
    print(f"✅ 哲学思辨管线完成")
    print(f"   最终题数: {len(final_questions)}")
    print(f"   总耗时: {elapsed}s")
    print(f"   批次ID: {batch_id}")
    print(f"{'='*60}")

    return {
        "generated_questions": final_questions,
        "review_results": reviews,
        "current_batch_id": batch_id,
        "history": [f"philosophy: {len(topics)}话题, {len(final_questions)}题入库, {elapsed}s"],
    }
