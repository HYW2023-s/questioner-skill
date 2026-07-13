"""质量评估 Agent：评估每道题目，不合格触发重生成。"""
import json
from state import QuestionerState
from llm_client import chat
from config.apikey import EVALUATION_MODEL
from config.settings import MAX_RETRY_COUNT

QUALITY_REVIEW_PROMPT = """你是中小学AI竞赛题目质量评估专家。评估每道题目的质量。

## ★★★ 学科自适应（最高优先级）★★★
先判断题目所属学科，据此调整评估标准：
- AI / 人工智能学科 → 执行下方全部标准，含 AI 相关性一票否决
- 非 AI 学科（生物 / 历史 / 物理 / 化学 / 语文等）→ 【不执行 AI 相关性一票否决】；把"AI相关性"维度替换为"学科科学准确性"（概念、史实、公式是否正确），其余维度照常评估
- 数学×AI 学科 → 按下方数学题规则（单向映射检验，不执行一票否决）


★ 审核不通过时，必须在 issues 里详细说明原因和改进建议，方便后续二次生成。

评估标准（6维，满分100分）：
1. 科学性（权重25%）：概念准确，无知识性错误
2. AI相关性（权重20%）：核心必须涉及AI的数据/算法/算力或衍生概念。
   - 纯AI题：一票否决——不涉及AI核心概念直接 passed=false
   - 数学题（关键变化！）：不执行一票否决！改为检查」单向映射「+」学科边界「
     · 单向映射：必须能同时回答"考了哪个AI原理？"和"考了哪个数学知识点？"——两个答案都清晰才算合格
     · 学科边界：不能依赖超纲数学知识。若需超纲内容，题干必须提供公式
   - 开源硬件题：不执行一票否决，改为检查是否与AI/硬件知识相关
3. 适龄性（权重15%）：题干语言和认知要求匹配目标学段
4. 思维性（权重15%）：考查理解/分析/应用，非单纯记忆
5. 规范性（权重10%）：选项设计合理，答案唯一
6. ★ 难度匹配（权重15%）★：tier是否匹配学段（primary→1-2, junior→2-3, senior→3-4）

★★★ 情境疲劳检验 ★★★
以下主语和场景已被严重过度使用（"小明"占42%，"小X"系列占47%），检测到以下情况时在 issues 中标记"情境疲劳"：
- 题干以"小明"开头 → 提示换成其他角色或直接描述场景
- 场景重复使用"智能音箱""扫地机器人""手机拍照" → 提示换一个AI应用场景
建议替代角色：一个学生、一位同学、学校科技社团、某个具体职业的人（医生/司机/农民）
建议替代场景：智能家居、智慧校园、AI医疗、AI农业、无人配送、AI翻译耳机等

输出JSON：
{{
  "reviews": [
    {{
      "question_id": "xxx",
      "passed": true/false,
      "score": 0.85,
      "reason": "评估理由",
      "dimensions": {{"scientific": 4, "ai_relevance": 5, "age_appropriate": 4, "thinking": 4, "format": 4, "difficulty_match": 4}},
      "suggested_tier": 2,
      "issues": ["问题描述+改进建议"],
      "regenerate_hint": "如果不通过，给出重生成的简要指引（如：请把此题改为情境分析型，增加计算步骤）"
    }}
  ]
}}

注意：
- 纯AI题必须与AI强相关
- 数学题做单向映射检验，不执行一票否决
- 开源硬件题检查硬件与AI的关联度，不执行一票否决
- score >= 0.6 且 passed=true 的题目可以入库

请严格按照以上JSON格式输出，以左花括号开头。
"""


def quality_reviewer_node(state: QuestionerState) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    questions = state.get("generated_questions", [])
    if not questions:
        return {"history": ["quality_reviewer: 无题目待评估"]}

    # 评估最近生成的题目（未评估过的）
    reviewed = [r.get("question_id") for r in state.get("review_results", []) if isinstance(r, dict)]
    pending = [q for q in questions if q.get("id") not in reviewed]

    if not pending:
        return {"history": ["quality_reviewer: 所有题目已评估"]}

    # ★ 单题并发审核：每道题独立调 API，20 并发
    MAX_CONCURRENT = 20
    batch = pending[:MAX_CONCURRENT]

    def review_one(q):
        """审核单道题。"""
        import re
        q_json = json.dumps({k: q.get(k) for k in ["id", "type", "difficulty", "subject", "content", "answer", "explanation", "knowledge_tag"]}, ensure_ascii=False)
        prompt = f"请评估以下这道题目：\n{q_json}"

        for attempt in range(3):
            try:
                response = chat(
                    [{"role": "system", "content": QUALITY_REVIEW_PROMPT},
                     {"role": "user", "content": prompt}],
                    temperature=0.3, max_tokens=1500, json_mode=False, model=EVALUATION_MODEL, timeout=120,
                )
                result = json.loads(response)
                if isinstance(result, dict):
                    reviews = result.get("reviews", [])
                    if reviews and isinstance(reviews, list):
                        r = reviews[0]
                        if isinstance(r, dict):
                            r["question_id"] = q.get("id")
                            return r
            except Exception:
                continue
        return None

    reviews = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as ex:
        futures = {ex.submit(review_one, q): q for q in batch}
        for f in as_completed(futures):
            try:
                r = f.result()
                if r:
                    reviews.append(r)
            except Exception:
                pass

    # ★ 把评分写回 generated_questions 中的对应题目
    for review in reviews:
        if not isinstance(review, dict):
            continue
        qid = review.get("question_id")
        for q in batch:
            if q.get("id") == qid:
                q["quality_score"] = review.get("score", 0)
                break

    # 标记不合格题目需要重试（最多1次）
    retry_questions = []
    for review in reviews:
        if not isinstance(review, dict):
            continue
        qid = review.get("question_id")
        passed = review.get("passed", False)
        review["retry_count"] = 0

        if not passed:
            # 找到原题，检查是否已经重试过
            for q in batch:
                if q.get("id") == qid:
                    q["retry_count"] = q.get("retry_count", 0) + 1
                    if q["retry_count"] <= 1:
                        # 第一次不通过 → 加入重生成队列，附上 regenerate_hint
                        q["_regenerate_hint"] = review.get("regenerate_hint", "")
                        retry_questions.append(q)
                    else:
                        # 已重试过 → 不再重试，降级强制通过
                        review["passed"] = True
                        review["reason"] = review.get("reason", "") + " [重试超限，强制通过]"
                    break

    passed_count = sum(1 for r in reviews if isinstance(r, dict) and r.get('passed'))
    result_dict = {
        "review_results": reviews,
        "pending_questions": retry_questions,
        "history": [
            f"quality_reviewer: 评估 {len(reviews)} 题, "
            f"通过 {passed_count} 题, "
            f"需重生成 {len(retry_questions)} 题"
        ],
    }

    return result_dict
