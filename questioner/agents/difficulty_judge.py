"""难度评判 Agent：出题完成后对整批题目做难度分布评价。只报告不卡通过。"""
import json
from state import QuestionerState
from llm_client import chat

DIFFICULTY_JUDGE_PROMPT = """你是中小学AI竞赛题目难度与知识点评估专家。

评估维度：
1. ★ 难度均衡性：tier 1-5 的分布是否合理
2. ★ 知识点标注（新增）：检查每道题的 knowledge_tag 是否正确。如果不正确，给出正确的 knowledge_tag。
   - 从知识库 knowledge_tags 表中选择已有的标签
   - 数学题标签格式为"数学×AI：知识点名"
   - 开源硬件题标签应涉及Arduino/树莓派/传感器/物联网
3. ★ 数学×AI结合度：数学题是否都与AI场景绑定
4. ★ 课纲覆盖：题目是否覆盖了对应的课纲主题

输出JSON：
{{
  "difficulty_report": {{
    "batch_id": "xxx",
    "overall_score": 0.85,
    "tier_distribution": {{"1": 30, "2": 20}},
    "issues": ["问题描述"],
    "suggestions": ["改进建议"],
    "math_ai_mapping_quality": "good|acceptable|poor",
    "curriculum_coverage": ["已覆盖主题"],
    "curriculum_gaps": ["缺失主题"]
  }},
  "tag_corrections": [
    {{"question_id": "xxx", "current_tag": "旧标签", "correct_tag": "新标签", "reason": "修正理由"}}
  ]
}}

注意：
- 只做评判报告，不拒绝题目入库
- tag_corrections 只填需要修正的题目，正确的题目不列在这里
- correct_tag 必须从 knowledge_tags 表中选择已有标签，不确定时填 null

请严格按照以上JSON格式输出，以左花括号开头。
"""


def difficulty_judge_node(state: QuestionerState) -> dict:
    questions = state.get("generated_questions", [])
    if not questions:
        return {"history": ["difficulty_judge: 无题目待评估"]}

    # 统计当前批次的难度分布
    tier_dist = {}
    for q in questions:
        tier = q.get("difficulty_tier")
        if tier:
            tier_dist[str(tier)] = tier_dist.get(str(tier), 0) + 1

    diff_dist = {}
    for q in questions:
        d = q.get("difficulty", "unknown")
        diff_dist[d] = diff_dist.get(d, 0) + 1

    type_dist = {}
    for q in questions:
        t = q.get("type", "unknown")
        type_dist[t] = type_dist.get(t, 0) + 1

    # 课纲覆盖
    curriculum = {}
    for q in questions:
        ct = q.get("curriculum_theme", "unknown")
        curriculum[ct] = curriculum.get(ct, 0) + 1

    # 加载知识库标签
    import pymysql
    all_tags = []
    conn = None
    try:
        conn = pymysql.connect(host="localhost", port=3306, user="root", password=os.environ.get("MYSQL_PASSWORD", ""), database="questioner")
        with conn.cursor() as cur:
            cur.execute("SELECT tag_name FROM knowledge_tags ORDER BY tag_name")
            all_tags = [r[0] for r in cur.fetchall()]
    except Exception:
        pass
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass

    q_summary = []
    for q in questions:
        q_summary.append({
            "id": q.get("id"), "type": q.get("type"), "difficulty": q.get("difficulty"),
            "subject": q.get("subject"), "knowledge_tag": q.get("knowledge_tag", ""),
            "stem": (q.get("content", {}).get("stem", q.get("stem", "")) if isinstance(q.get("content"), dict) else q.get("stem", ""))[:120],
        })

    prompt = (
        f"批次题目数: {len(questions)}\n"
        f"知识库标签({len(all_tags)}个): {', '.join(all_tags[:30])}...\n"
        f"难度分布(学段): {json.dumps(diff_dist, ensure_ascii=False)}\n"
        f"难度分布(tier): {json.dumps(tier_dist, ensure_ascii=False)}\n"
        f"题型分布: {json.dumps(type_dist, ensure_ascii=False)}\n"
        f"课纲覆盖: {json.dumps(curriculum, ensure_ascii=False)}\n"
        f"题目摘要: {json.dumps(q_summary, ensure_ascii=False)[:3000]}"
    )

    try:
        response = chat(
            [{"role": "system", "content": DIFFICULTY_JUDGE_PROMPT}, {"role": "user", "content": prompt}],
            temperature=0.3, max_tokens=2000, json_mode=False, model="deepseek-v4-pro",
        )
        result = json.loads(response)
        report = result.get("difficulty_report", result)
        tag_corrections = result.get("tag_corrections", [])
    except json.JSONDecodeError:
        report = {"overall_score": 0, "issues": [f"JSON解析失败 raw={response[:200]}"], "suggestions": []}
        tag_corrections = []

    # 应用 tag_corrections 到数据库（复用连接）
    if tag_corrections:
        conn2 = None
        try:
            conn2 = pymysql.connect(host="localhost", port=3306, user="root", password=os.environ.get("MYSQL_PASSWORD", ""), database="questioner")
            with conn2.cursor() as cur:
                for tc in tag_corrections:
                    qid = tc.get("question_id")
                    correct = tc.get("correct_tag")
                    if qid and correct and correct != "null":
                        cur.execute("UPDATE questions SET knowledge_tag=%s WHERE id=%s", (correct, qid))
                conn2.commit()
        except Exception:
            pass
        finally:
            if conn2:
                try:
                    conn2.close()
                except Exception:
                    pass

    return {
        "difficulty_report": report,
        "tag_corrections_count": len(tag_corrections),
        "history": [f"difficulty_judge: 批次评价完成, 得分 {report.get('overall_score', '?')}, 标签修正 {len(tag_corrections)} 题"],
    }
