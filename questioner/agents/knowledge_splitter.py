"""知识点拆分 Agent：将知识点细化成可出题的考点列表。"""
import json
from state import QuestionerState
from llm_client import chat
from config.apikey import EVALUATION_MODEL

KNOWLEDGE_SPLITTER_PROMPT = """你是中小学AI教育专家。根据用户需求，将知识点拆分为可出题的考点。

★★★ 拆分粒度规则 ★★★
1. 表格中的每一行（如 M1、M2、H1、H2 等编号行）都是独立的知识点，必须拆分为独立考点
2. 每个"数学知识点 → AI原理"的对应关系 = 一个考点
3. ★★★ 标题必须包含数学知识点名称 ★★★
   正确示例："一次函数y=kx+b与线性回归"、"导数与梯度下降"、"贝叶斯公式与朴素贝叶斯"
   错误示例："人工智能基础"、"序列到序列模型"、"自注意力机制" ← 纯AI标题绝对不允许！
   格式要求：标题中必须出现数学概念（如函数、导数、概率、矩阵、向量等）
4. 如果材料中有 N 个编号行（M1~M8 或 H1~H10），就要拆出 N 个考点，不能少
5. ★★★ 这是数学与AI交叉的知识点，不是纯AI概念 ★★★

对每个考点输出：
- title: 考点名称（必须包含数学概念，如"一次函数y=kx+b与线性回归"）
- detail: 考察内容说明（含数学知识点+对应AI原理）
- grade_level: 适用年级（primary/junior/senior）
- exam_focus: 必须填 "数学×AI"
- difficulty_suggest: 建议难度（basic/medium/hard）

输出JSON格式：
{{"knowledge_points": [...], "summary": "整体说明"}}

要求：
1. 考点标题必须包含数学知识点，绝不能是纯AI概念
2. exam_focus 必须填 "数学×AI"
3. 有多少个编号行就拆多少个考点，上不封顶，不要遗漏任何一行
请严格按照以上JSON格式输出，以左花括号开头。
"""


GENERIC_SPLITTER_PROMPT = """你是中小学AI教育专家。根据用户需求，将材料拆分为可出题的考点。

★★★ 拆分粒度规则 ★★★
1. 表格中的每一行（编号行）都是独立的知识点，必须拆分为独立考点
2. 每个考点粒度适中：不要一章一个（过粗），也不要一句话一个（过细）
3. 材料中有 N 个编号条目就拆 N 个考点，不要遗漏
4. 与人工智能/开源硬件无关的内容跳过

对每个考点输出：
- title: 考点名称（具体、可出题，如"卷积神经网络的局部感受野"）
- detail: 考察内容说明（100字以内）
- grade_level: 适用年级（primary/junior/senior）
- exam_focus: 概念理解|技术原理|应用场景|伦理辨析
- difficulty_suggest: 建议难度（basic/medium/hard）

输出JSON格式：
{{"knowledge_points": [...], "summary": "整体说明"}}
请严格按照以上JSON格式输出，以左花括号开头。
"""


def knowledge_splitter_node(state: QuestionerState) -> dict:
    # 幂等：用 _split_done 标记判断是否已拆分，避免 operator.add 累加时误判
    if state.get("_split_done"):
        return {"history": ["knowledge_splitter: 已拆分过，跳过"]}

    user_request = state["user_request"]
    instruction = state.get("instruction", "")

    # ★ 快速路径：单个知识点文件（内容已包含"知识点"标题）→ 直接解析，不调LLM
    source_files = state.get("source_files", [])
    if source_files and len(source_files) == 1:
        try:
            with open(source_files[0]) as f:
                raw = f.read()
            # 检测是否是单知识点模式：有"## 数学知识点"和"## 对应AI原理"等标记
            import re
            # 提取标题（# 开头行）
            title_match = re.search(r'^#\s+(.+)$', raw, re.MULTILINE)
            math_match = re.search(r'##\s*数学知识点\s*\n(.+?)(?:\n##|\Z)', raw, re.DOTALL)
            ai_match = re.search(r'##\s*对应AI原理\s*\n(.+?)(?:\n##|\Z)', raw, re.DOTALL)
            direct_match = re.search(r'##\s*出题方向\s*\n(.+?)(?:\n##|\Z)', raw, re.DOTALL)

            kp_title = title_match.group(1).strip() if title_match else user_request
            kp_detail = ""
            if math_match: kp_detail += math_match.group(1).strip()
            if ai_match: kp_detail += "\n" + ai_match.group(1).strip()
            if direct_match: kp_detail += "\n出题方向：" + direct_match.group(1).strip()
            kp_detail = kp_detail.strip()

            if kp_detail:
                return {
                    "knowledge_points": [{"title": kp_title, "detail": kp_detail[:2000], "grade_level": "primary"}],
                    "_split_done": True,
                    "history": [f"knowledge_splitter: 单知识点快速解析 → 1个考点"],
                }
        except Exception:
            pass  # 快速路径失败，回退到LLM拆分

    # 构建材料文本：优先从 processed_materials 取，没有则直接读源文件
    material_text = ""
    materials = state.get("processed_materials", [])
    if materials:
        material_text = "以下是从文件中提取的内容：\n"
        for m in materials[:20]:
            title = m.get("title", m.get("original_text", ""))[:100]
            detail = m.get("detail", m.get("subject", ""))[:200]
            material_text += f"- {title}\n  {detail}\n"
        material_text += "\n"
    else:
        if source_files:
            material_text = "以下是知识点文件内容：\n"
            for fp in source_files:
                try:
                    with open(fp) as f:
                        content = f.read()[:8000]
                    material_text += f"\n--- {fp} ---\n{content}\n"
                except Exception:
                    pass
            material_text += "\n"

    prompt = f"{material_text}用户需求：{user_request}\n补充指令：{instruction}"

    # ★ 按材料内容选 prompt：数学×AI 材料用数学专用规则，其余用通用规则
    # （此前对所有材料强制"标题必须包含数学概念"，普通AI/硬件知识点被强套数学框架）
    probe = (material_text + user_request)[:4000]
    is_math = ("数学" in probe) and any(
        kw in probe for kw in ["函数", "导数", "概率", "矩阵", "向量", "方程", "统计", "几何", "AI原理"])
    system_prompt = KNOWLEDGE_SPLITTER_PROMPT if is_math else GENERIC_SPLITTER_PROMPT

    response = chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5, max_tokens=3000, json_mode=False, model=EVALUATION_MODEL,
    )

    try:
        result = json.loads(response)
        kps = result.get("knowledge_points", [])
    except json.JSONDecodeError:
        print(f"[knowledge_splitter] JSON解析失败 raw={response[:300]}")
        kps = [{"title": "解析失败", "detail": response[:200]}]

    return {
        "knowledge_points": kps,
        "_split_done": True,
        "history": [f"knowledge_splitter: 拆解出 {len(kps)} 个考点"],
    }
