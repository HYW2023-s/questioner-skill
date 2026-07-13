"""LangGraph 编排器：三模式分离 + 统一入口。"""
import time
import os
from state import QuestionerState
from logger import get_logger
from workflow_logger import WorkflowLogger, set_workflow_log
from graphs import build_textbook_graph, build_knowledge_graph
from agents.material_processor import material_processor_node
from agents.knowledge_splitter import knowledge_splitter_node

log = get_logger("orchestrator")


def run_pipeline(user_request: str, source_files: list[str] | None = None,
                  mode: str = "auto", limit: int = 0) -> dict:
    """运行出题流程。自动检测或手动指定模式。

    Args:
        user_request: 需求描述
        source_files: 文件路径列表
        mode: "auto"/"textbook"/"rewrite"/"knowledge"/"reject"/"philosophy"
        limit: 限制数量。reject 模式=处理题数；textbook/knowledge 模式=目标总题数
               （0=按每知识点45题标准）
    """
    log.info("开始出题流程", user_request=user_request[:100],
             files_count=len(source_files or []), mode=mode)

    wf_log = WorkflowLogger("pipeline", user_request[:80])
    set_workflow_log(wf_log)
    t0 = time.time()

    # 自动检测模式
    if mode == "auto":
        mode = _detect_mode(source_files or [], user_request)
        log.info(f"自动检测模式: {mode}")

    initial_state: QuestionerState = {
        "user_request": user_request,
        "source_type": mode,
        "source_files": source_files or [],
        "processed_materials": [],
        "knowledge_points": [],
        "question_plan": {},
        "generated_questions": [],
        "review_results": [],
        "current_batch_id": "",
        "target_total": limit if mode in ("textbook", "knowledge") else 0,
        "status": "processing",
        "next_agent": "",
        "instruction": "",
        "history": [],
        "errors": [],
    }

    if mode == "rewrite":
        # 改写模式：Python 直连（不在 LangGraph 中）
        log.info("改写模式：Python 管线")
        state = _run_rewrite(initial_state)
    elif mode == "reject":
        # 驳回改造模式：Python 直连（分析→改造→按需配图→入库）
        log.info("驳回改造模式：Python 管线")
        state = _run_reject(initial_state, limit)
    elif mode == "philosophy":
        # 哲学思辨模式：Python 直连（话题树→出题→审核→入库→去重）
        log.info("哲学思辨模式")
        from agents.philosophy_pipeline import run_philosophy_pipeline
        md_path = source_files[0] if source_files else "哲学思辨话题树.md"
        state = run_philosophy_pipeline(md_path)
    elif mode == "textbook":
        # 教材模式：先 material_processor 提取知识点
        log.info("教材模式")
        mp_result = material_processor_node(initial_state)
        for k in ["processed_materials", "history"]:
            if k in mp_result:
                initial_state[k] = mp_result[k]
        app = build_textbook_graph()
        state = app.invoke(initial_state)
    else:
        # 知识点模式：Graph 内部自己处理 splitter
        log.info("知识点模式")
        app = build_knowledge_graph()
        state = app.invoke(initial_state)

    history = state.get("history", [])
    all_qs = state.get("generated_questions", [])
    batch_id = state.get("current_batch_id", "")
    log.info("出题完成", mode=mode, total=len(all_qs),
             history=" → ".join(history[-3:]) if history else "")

    # ★ 去重：非改写/驳回模式在入库后自动增量去重
    # 驳回改造的新题是对旧题的替换，不需要去重
    if mode not in ("rewrite", "reject") and all_qs:
        try:
            from agents.pipeline_dedup import dedup_new_questions
            t_dedup = time.time()
            dedup_result = dedup_new_questions(all_qs, batch_id)
            state.setdefault("history", []).append(
                f"dedup: 查重{dedup_result['new_checked']}题, "
                f"发现{dedup_result['duplicates_found']}重复, "
                f"标记{dedup_result['marked']}条, "
                f"耗时{time.time()-t_dedup:.1f}s"
            )
            log.info("去重完成", **dedup_result)
        except Exception as e:
            log.error("去重失败", error=str(e)[:200])
            state.setdefault("history", []).append(f"dedup: 失败 - {str(e)[:100]}")

    wf_log.finish({"generated": len(all_qs), "batch_id": batch_id,
                   "mode": mode, "elapsed": round(time.time() - t0, 1)})
    return state


def _detect_mode(files: list[str], request: str) -> str:
    """自动检测模式。"""
    for fp in files:
        if not os.path.exists(fp):
            continue
        fn = os.path.basename(fp)
        if "题库" in fn or "竞赛" in fn or "试卷" in fn:
            return "rewrite"
        if "教材" in fn or "课本" in fn:
            return "textbook"
        # 读内容判断
        try:
            with open(fp) as f:
                sample = f.read(5000)
        except:
            continue
        if len([l for l in sample.split('\n') if l.startswith('答案:')]) >= 5:
            return "rewrite"
    # 纯文本/MD 文件直接走知识点模式
    for fp in files:
        if not os.path.exists(fp):
            continue
        fn = os.path.basename(fp)
        if fn.endswith('.md'):
            return "knowledge"
    if "知识点" in request or "出题" in request:
        return "knowledge"
    return "knowledge"


def _run_rewrite(state: dict) -> dict:
    """改写模式：Python 直连管线（不经过 LangGraph）。"""
    import json, uuid
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from agents.storage import create_batch, save_question, finalize_batch
    from agents.material_processor import material_processor_node
    from llm_client import chat, BalanceError
    from config.apikey import GENERATION_MODEL

    # 1. 解析题目
    mp_result = material_processor_node(state)
    materials = mp_result.get("processed_materials", [])
    if not materials:
        return {"history": ["rewrite: 无题目"], "generated_questions": []}

    log.info(f"改写模式：{len(materials)} 题")

    # 2. 逐题改造（全量并发，去掉批次串行）
    REWRITE = """优化以下题目的题干和选项设计，保持答案和题型不变。原题：{stem} 选项：{opts} 答案：{ans} JSON：{fmt}"""

    def do_one(q):
        n = len(q.get('options', []))
        fmt = '{"type":"single_choice","difficulty":"junior","content":{"stem":"","options":[{...}]},"answer":{"correct":"A"}}' if n <= 4 else '{"type":"multi_choice","difficulty":"junior","content":{"stem":"","options":[{...}]},"answer":{"correct":["A","C"]}}'
        opts_str = ' '.join(f"{o.get('label','')}. {o.get('text','')}" for o in q.get('options', []))
        prompt = REWRITE.format(stem=q.get('stem','')[:400], opts=opts_str[:400], ans=str(q.get('answer',''))[:50], fmt=fmt)
        for _ in range(2):
            try:
                resp = chat([{"role":"user","content":prompt}], temperature=0.7, max_tokens=2000,
                          json_mode=False, model=GENERATION_MODEL)
                result = json.loads(resp)
                new_q = result if "questions" not in result else result["questions"][0]
                new_q["id"] = uuid.uuid4().hex[:8]
                new_q["difficulty"] = q.get("difficulty", "junior")
                new_q["source"] = "contest_rewrite"
                new_q["knowledge_tag"] = "大赛题库改造"
                new_q.setdefault("explanation", ""); new_q.setdefault("images", [])
                return new_q
            except: time.sleep(0.3)
        return None

    all_qs = []
    done = [0]
    lock = __import__('threading').Lock()

    def do_one_tracked(q, idx):
        r = do_one(q)
        with lock:
            if r:
                all_qs.append(r)
            done[0] += 1
            if done[0] % 50 == 0:
                log.info(f"改写进度: {done[0]}/{len(materials)}")
        return r

    with ThreadPoolExecutor(max_workers=20) as ex:
        futures = {ex.submit(do_one_tracked, q, i): i for i, q in enumerate(materials)}
        for f in as_completed(futures):
            try:
                f.result()
            except:
                pass

    # 3. 入库（save_question 内部自行管理连接；无 MySQL 时降级为仅内存返回）
    try:
        batch_id = create_batch(f"改写-{time.strftime('%H%M')}", "contest_reference", {})
    except Exception as e:
        batch_id = f"nodb_{time.strftime('%m%d%H%M%S')}"
        log.warning(f"MySQL不可用，跳过入库: {str(e)[:80]}")
        return {"generated_questions": all_qs, "current_batch_id": batch_id,
                "history": [f"rewrite: {len(all_qs)} 题生成完成（MySQL不可用，未入库）"]}
    saved = 0
    for q in all_qs:
        try:
            save_question(batch_id, q)
            saved += 1
        except Exception as e:
            log.error(f"改写入库失败 {q.get('id','?')}: {str(e)[:100]}")
    finalize_batch(batch_id, total=len(all_qs), passed=saved)

    return {"generated_questions": all_qs, "current_batch_id": batch_id,
            "history": [f"rewrite: {saved}/{len(all_qs)} 题入库"]}


def _run_reject(state: dict, limit: int = 0) -> dict:
    """驳回改造管线（Graph D）：Python 直连，逐题 分析→改造→增量入库。

    数据源：本地 featured_questions WHERE quality_pass = 0
    新题入库 quality_pass=1（新ID + 新batch），旧题不做修改。
    """
    import json, uuid
    from database import get_connection
    from agents.reject_analyzer import analyze_rejection
    from agents.reject_rewriter import rewrite_one_rejected
    from agents.storage import create_batch, save_question, finalize_batch

    # 加载驳回数据
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, question_type, difficulty, subject,
                       stem, answer_text, explanation_text,
                       options_text, images, content
                FROM featured_questions
                WHERE quality_pass = 0
                ORDER BY id
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    all_questions = []
    for row in rows:
        all_questions.append({
            "id": row[0], "question_type": row[1], "difficulty": row[2],
            "subject": row[3], "stem": row[4], "answer_text": row[5],
            "explanation_text": row[6], "options_text": row[7],
            "images": row[8],
            "content": json.loads(row[9]) if isinstance(row[9], str) else row[9],
            "suggestion": "quality_pass=0，需改造优化", "reviewer": "system",
        })

    total_loaded = len(all_questions)
    if limit > 0:
        all_questions = all_questions[:limit]

    log.info(f"驳回改造: 加载 {total_loaded} 道，处理 {len(all_questions)} 道")

    if not all_questions:
        return {"history": ["reject: 无驳回题目"], "generated_questions": []}

    # 创建批次
    batch_id = create_batch(
        f"驳回改造-{time.strftime('%m%d%H%M')}",
        "contest_reference", {},
    )

    all_qs = []
    stats = {"success": 0, "failed": 0, "reimaged": 0}
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lock = threading.Lock()
    done_counter = [0]

    # 无具体评委反馈时（占位 suggestion），跳过 LLM 分析直接走通用改造策略
    PLACEHOLDER_SUGGESTION = "quality_pass=0，需改造优化"
    DEFAULT_ANALYSIS = {
        "strategy": "general_rewrite",
        "action_items": ["优化题干表述和选项设计，修正可能的科学性问题"],
        "image_action": "keep", "difficulty_adjust": None,
        "summary": "无具体驳回原因，做整体优化改造",
    }

    def process_one(q):
        # ① 分析（占位反馈直接用默认策略，省一次 LLM 调用）
        if q["suggestion"] == PLACEHOLDER_SUGGESTION:
            analysis = dict(DEFAULT_ANALYSIS)
        else:
            analysis = analyze_rejection(q, q["suggestion"])
        if not analysis:
            return None
        # ② 改造
        new_q = rewrite_one_rejected(q, q["suggestion"], analysis)
        if not new_q:
            return None
        new_q["id"] = uuid.uuid4().hex[:8]
        new_q["source"] = f"rejected_rewrite:{q['id']}"
        new_q["quality_pass"] = 1
        return new_q

    with ThreadPoolExecutor(max_workers=10) as ex:
        futures = {ex.submit(process_one, q): q for q in all_questions}
        for f in as_completed(futures):
            try:
                new_q = f.result()
            except Exception as e:
                new_q = None
                log.error(f"驳回改造异常: {str(e)[:150]}")
            with lock:
                done_counter[0] += 1
                if new_q:
                    # ③ 增量入库（不删旧题）
                    try:
                        save_question(batch_id, new_q)
                        all_qs.append(new_q)
                        stats["success"] += 1
                    except Exception as e:
                        stats["failed"] += 1
                        log.error(f"入库失败 {new_q['id'][:8]}: {e}")
                else:
                    stats["failed"] += 1
                if done_counter[0] % 20 == 0:
                    log.info(f"驳回改造进度: {done_counter[0]}/{len(all_questions)}, 成功 {stats['success']}")

    finalize_batch(batch_id, total=stats["success"], passed=stats["success"])

    log.info(f"驳回改造完成: 成功 {stats['success']}, 失败 {stats['failed']}, 重配图 {stats['reimaged']}")

    return {
        "generated_questions": all_qs,
        "current_batch_id": batch_id,
        "history": [f"reject: 改造 {stats['success']}/{len(all_questions)} 题, "
                    f"失败 {stats['failed']}, 重配图 {stats['reimaged']}"],
    }
