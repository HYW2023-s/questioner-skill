"""题目小组长 Agent：规划出题策略，分发到各题型 Agent。"""
import json
from state import QuestionerState
from llm_client import chat
from config.apikey import EVALUATION_MODEL

QUESTION_LEADER_PROMPT = """你是中小学竞赛题目小组长。你具备跨学科出题能力，可以处理任意学科的知识点。

根据知识点列表和用户需求，制定出题计划。

## ★ 学科自适应

根据用户指定的学科，自动调整出题策略：

- **人工智能/AI**：注重AI素养框架（人智观念、技术实现、智能思维、伦理责任）
- **数学**（含数学×AI）：数学知识绑定实际应用场景，多出计算型填空和仿真题
- **开源硬件/编程**：注重硬件与AI的关联、动手实践能力
- **物理/化学/生物/科学**：侧重实验思维、概念辨析和计算应用
- **历史/地理/政治**：多出判断辨析、因果分析和配对题
- **语文/英语/语言**：侧重阅读理解、语法判断和填空
- **哲学/思辨**：多出开放性问答和分析题
- **其他学科**：根据学科特点灵活调整题型权重

## ★★★ 每知识点出题数量标准（硬性约束，必须遵守）★★★

每个知识点按以下数量出题，同一题型要从多个角度、多个场景、不同参数充分挖掘：

| 题型 | 每知识点题数 | 多样性要求 |
|------|------------|-----------|
| single_choice（单选） | 10 道 | 不同场景、不同角度、不同参数、不同生活情境 |
| multi_choice（多选） | 8 道 | 不同概念辨析、不同组合方式 |
| true_false（判断） | 10 道 | 正误辨析、不同误区角度、不同概念的对错判断 |
| fill_blank（填空） | 8 道 | 不同计算参数、不同关键概念填空 |
| matching（配对） | 3 道 | 不同概念匹配组合 |
| simulation（仿真） | 3 道 | 不同场景模拟/实验设计 |
| essay_question（问答） | 3 道 | 不同层次分析、不同情境 |

计算公式：total = 知识点数量 × (10+8+10+8+3+3+3) = 知识点数量 × 45
允许 ±20% 浮动（即每知识点 36~54 道）。

## 难度标准

- 小学(primary)：感知体验为主，基础题48%，中等38%，难题14%
- 初中(junior)：理解应用为主，基础题50%，中等30%，难题20%
- 高中(senior)：设计创造为主，基础题40%，中等35%，难题25%

## 输出JSON

{{
  "plan": {{
    "single_choice": {{"count": N, "difficulty": "primary|junior|senior"}},
    "multi_choice": {{"count": N, "difficulty": "primary|junior|senior"}},
    "fill_blank": {{"count": N, "difficulty": "primary|junior|senior"}},
    "true_false": {{"count": N, "difficulty": "primary|junior|senior"}},
    "matching": {{"count": N, "difficulty": "primary|junior|senior"}},
    "simulation": {{"count": N, "difficulty": "primary|junior|senior"}},
    "essay_question": {{"count": N, "difficulty": "junior|senior"}}
  }},
  "total": N,
  "reasoning": "规划理由",
  "subject_category": "学科分类（如 人工智能/数学/物理/历史 等）"
}}

## 重要规则

1. ★ 必须按每知识点出题数量标准计算 total，不允许只出1-2道敷衍 ★
2. 每个知识点从多个角度出题：场景不同、参数不同、问法不同，避免雷同
3. 数学/理科类知识点多出仿真和填空（计算型）
4. 7种题型都必须覆盖，不允许跳过任何题型
5. 如果用户指定了 target_count，按比例缩放上述标准
6. ★ 非AI学科（如历史、地理、语文）不需要排除知识点黑名单，所有知识点都可以出题
7. ★ 对于非AI学科，自动禁用AI素养框架的四大维度占比，改用学科自己的评审标准
请严格按照以上JSON格式输出，以左花括号开头。
"""


def question_leader_node(state: QuestionerState) -> dict:
    # 幂等：如果已有出题计划，跳过不重复规划
    if state.get("question_plan"):
        return {"history": ["question_leader: 已有出题计划，跳过"]}

    kps = state.get("knowledge_points", [])
    user_request = state["user_request"]
    instruction = state.get("instruction", "")

    # 判断是否为 AI 学科（只有 AI 需要过滤黑名单知识点）
    ai_keywords = ["AI", "人工智能", "机器学习", "深度学习", "神经网络", "计算机视觉",
                   "自然语言处理", "图像识别", "语音识别", "推荐系统", "数据挖掘",
                   "大模型", "LLM", "Agent", "RAG"]
    is_ai_subject = any(kw.lower() in user_request.lower() for kw in ai_keywords)

    if is_ai_subject:
        blacklist = ["学术会议", "论文", "部署", "面试", "作品集", "技术社区",
                     "GitHub", "Docker", "Kubernetes", "TGI", "vLLM", "ONNX",
                     "TensorRT", "监控与日志", "算法题", "系统设计", "云端部署"]
        filtered_kps = [kp for kp in kps if not any(b in kp.get("title", "") for b in blacklist)]
        if filtered_kps:
            kps = filtered_kps

    # 防空：知识点全部被黑名单过滤后，使用原始列表
    if not kps:
        return {"history": ["question_leader: 无可用知识点（全部被黑名单过滤）"], "question_plan": {}}

    kp_summary = json.dumps(kps, ensure_ascii=False, indent=2) if kps else "暂无知识点"

    prompt = (
        f"用户需求：{user_request}\n"
        f"补充指令：{instruction}\n"
        f"知识点列表：\n{kp_summary}\n"
        f"可用知识点数：{len(kps)}"
    )

    response = chat(
        [{"role": "system", "content": QUESTION_LEADER_PROMPT}, {"role": "user", "content": prompt}],
        temperature=0.5, max_tokens=2000, json_mode=False, model=EVALUATION_MODEL,
    )

    kp_count = max(len(kps), 1)

    try:
        result = json.loads(response)
        plan = result.get("plan", {})
    except json.JSONDecodeError:
        print(f"[question_leader] JSON解析失败 raw={response[:300]}")
        plan = {}

    # ★ 强制按每知识点45题标准覆盖，不受 LLM 不稳定性影响
    # 单知识点标准：单选10 + 多选8 + 判断10 + 填空8 + 配对3 + 仿真3 + 问答3 = 45
    plan = {
        "single_choice": {"count": 10 * kp_count, "difficulty": plan.get("single_choice", {}).get("difficulty", "junior") if isinstance(plan.get("single_choice"), dict) else "junior"},
        "multi_choice": {"count": 8 * kp_count, "difficulty": plan.get("multi_choice", {}).get("difficulty", "junior") if isinstance(plan.get("multi_choice"), dict) else "junior"},
        "fill_blank": {"count": 8 * kp_count, "difficulty": plan.get("fill_blank", {}).get("difficulty", "junior") if isinstance(plan.get("fill_blank"), dict) else "junior"},
        "true_false": {"count": 10 * kp_count, "difficulty": plan.get("true_false", {}).get("difficulty", "junior") if isinstance(plan.get("true_false"), dict) else "junior"},
        "matching": {"count": 3 * kp_count, "difficulty": plan.get("matching", {}).get("difficulty", "junior") if isinstance(plan.get("matching"), dict) else "junior"},
        "simulation": {"count": 3 * kp_count, "difficulty": plan.get("simulation", {}).get("difficulty", "junior") if isinstance(plan.get("simulation"), dict) else "junior"},
        "essay_question": {"count": 3 * kp_count, "difficulty": plan.get("essay_question", {}).get("difficulty", "senior") if isinstance(plan.get("essay_question"), dict) else "senior"},
    }

    total = 45 * kp_count

    # ★ 用户指定目标题数时按比例缩放（run_pipeline(limit=N)），避免大文件失控
    target_total = state.get("target_total", 0) or 0
    if target_total > 0 and target_total < total:
        ratio = target_total / total
        for qtype, spec in plan.items():
            spec["count"] = max(1, round(spec["count"] * ratio))
        total = sum(spec["count"] for spec in plan.values())
        return {
            "question_plan": plan,
            "history": [f"question_leader: 规划 {total} 道题（目标{target_total}，按比例缩放）"],
        }

    return {
        "question_plan": plan,
        "history": [f"question_leader: 规划 {total} 道题（{kp_count}知识点×45）"],
    }
