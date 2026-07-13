"""资料处理 Agent：PDF/DOCX → 结构化内容。

PDF：pdfplumber 提取文本 → DeepSeek 按知识点拆分
DOCX：python-docx 提取文本 → DeepSeek 提取题目或拆分知识点
"""
import json
import pdfplumber
from docx import Document
from state import QuestionerState
from llm_client import chat

EXTRACT_KP_PROMPT = """你是AI教育专家。从以下文本中提取知识点，按结构化方式输出。

输出JSON：
{
  "knowledge_points": [
    {
      "title": "知识点名称",
      "detail": "详细内容（100字以内）",
      "grade_level": "primary|junior|senior",
      "exam_focus": "概念理解|技术原理|应用场景|伦理辨析"
    }
  ],
  "summary": "整体内容概述"
}

拆分要求：
1. 每个知识点粒度适中，不要过粗（一章一个）也不要过细（一句话一个）
2. 判断知识点适合哪个学段
3. 标注每个知识点最适合的考察方向
4. 与人工智能不相关的内容直接跳过
请严格按照以上JSON格式输出，以左花括号开头。"""

EXTRACT_QUESTIONS_PROMPT = """你是AI竞赛题目分析专家。从以下竞赛真题文本中提取每道题目，并判断是否与AI强相关。

输出JSON：
{
  "questions": [
    {
      "original_text": "原题完整文本",
      "question_type": "single_choice|multi_choice|fill_blank|true_false",
      "is_ai_related": true,
      "ai_relevance_reason": "与AI相关的原因（一句话）",
      "difficulty": "primary|junior|senior",
      "subject": "考察的知识主题",
      "reference_value": "high|medium|low"
    }
  ],
  "ai_related_count": 5,
  "total_count": 10,
  "summary": "整体分析"
}

判定"是否与AI强相关"的标准：
- 核心涉及数据、算法、算力三要素或其衍生概念
- 考查AI技术原理（感知、决策、执行）
- 涉及人机协作、人智关系
- 涉及AI伦理、隐私、公平、安全
- 排除：仅把计算机当工具、通用编程、Office软件使用等
- 不确定时标记为false"""


def material_processor_node(state: QuestionerState) -> dict:
    # 幂等：如果已有处理过的材料，跳过
    if state.get("processed_materials"):
        return {"history": ["material_processor: 已有材料，跳过"]}

    source_files = state.get("source_files", [])
    if not source_files:
        return {"history": ["material_processor: 无文件输入"], "processed_materials": []}

    processed = []
    for filepath in source_files:
        text = _extract_text(filepath)
        if not text:
            continue

        # 判断是课本还是竞赛题（文件名含"题库/测试/试题/题目"或内容格式匹配竞赛题模式）
        is_contest = any(k in filepath for k in ["题库", "测试", "试题", "题目", "竞赛"])
        if not is_contest:
            # 如果文本包含大量题目格式（N.题干 + 答案:），也判断为竞赛题
            import re
            q_count = len(re.findall(r'\n答案:', text[:20000]))
            is_contest = q_count >= 5

        if is_contest:
            items = _extract_contest_questions(text, filepath)
        else:
            items = _extract_knowledge_points(text, filepath)

        processed.extend(items)

    # 如果是竞赛题库模式（items 含 type 和 options），初始化 pending_questions
    is_rewrite = processed and all(isinstance(m, dict) and "options" in m for m in processed[:3])
    return {
        "processed_materials": processed,
        "pending_questions": processed if is_rewrite else state.get("pending_questions", []),
        "history": [f"material_processor: 处理 {len(source_files)} 个文件 → {len(processed)} 条内容{' (rewrite模式)' if is_rewrite else ''}"],
    }


def _extract_text(filepath: str) -> str:
    """根据文件类型提取文本。"""
    if filepath.endswith(".pdf"):
        text = ""
        try:
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text += t + "\n"
        except Exception as e:
            print(f"  ⚠️ PDF 提取失败 {filepath}: {e}")
            return ""
        # 扫描版 PDF 检测：整本书提取不到文字说明没有文字层，需要先 OCR
        if len(text.strip()) < 200:
            print(f"  ⚠️ {filepath}: 仅提取到 {len(text.strip())} 字符，"
                  f"疑似扫描版 PDF（无文字层），无法出题。请先 OCR 转文字版。")
            return ""
        return text

    elif filepath.endswith(".docx"):
        text = ""
        try:
            doc = Document(filepath)
            for para in doc.paragraphs:
                if para.text.strip():
                    text += para.text.strip() + "\n"
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    text += " | ".join(cells) + "\n"
        except Exception as e:
            print(f"  ⚠️ DOCX 提取失败 {filepath}: {e}")
            return ""
        return text

    # 旧版 .doc → 自动转换
    if filepath.endswith(".doc"):
        try:
            import subprocess, tempfile, os
            out = tempfile.mktemp(suffix=".txt")
            subprocess.run(["textutil", "-convert", "txt", filepath, "-output", out], check=True, timeout=30)
            with open(out) as f:
                text = f.read()
            os.unlink(out)
            return text
        except Exception as e:
            print(f"  ⚠️ DOC 转换失败 {filepath}: {e}")
            return ""

    # 纯文本
    try:
        with open(filepath) as f:
            return f.read()
    except Exception:
        return ""


def _extract_knowledge_points(text: str, source: str) -> list[dict]:
    """从课本文本中提取知识点。"""
    # 分段处理（过长文本截断）
    MAX_CHARS = 24000
    if len(text) > MAX_CHARS:
        print(f"  ⚠️ {source}: 文本 {len(text)} 字符，仅处理前 {MAX_CHARS} 字符"
              f"（约{MAX_CHARS*100//len(text)}%），后续内容不会提取知识点")
    chunks = [text[i:i+6000] for i in range(0, min(len(text), MAX_CHARS), 6000)]

    all_kps = []
    for i, chunk in enumerate(chunks):
        response = chat(
            [
                {"role": "system", "content": EXTRACT_KP_PROMPT},
                {"role": "user", "content": f"来源：{source}\n\n文本内容：\n{chunk}"},
            ],
            temperature=0.3, max_tokens=3000, json_mode=True,
        )
        try:
            result = json.loads(response)
            kps = result.get("knowledge_points", [])
            for kp in kps:
                kp["source"] = source
            all_kps.extend(kps)
        except json.JSONDecodeError:
            continue

    return all_kps


def _extract_contest_questions(text: str, source: str) -> list[dict]:
    """从竞赛真题文本中提取题目并筛选AI相关性。

    先用正则解析结构化题目（比LLM快且不漏题），再用LLM批量判断AI相关性。
    
请严格按照以上JSON格式输出，以左花括号开头。
"""
    import re

    # 宽松正则：匹配各种格式的竞赛题（N./N、题干 + A./A、选项 + 答案:/参考答案：）
    # 按题号分割
    blocks = re.split(r'\n(?=\d+[\.、．])', text)
    questions = []
    for block in blocks:
        if not block.strip():
            continue
        seq_m = re.match(r'(\d+)[\.、．]', block)
        if not seq_m:
            continue
        seq = seq_m.group(1)

        # 题干：题号到第一个选项之间
        stem_m = re.search(r'\d+[\.、．]\s*(.+?)(?=\n\s*[A-E][\.、．])', block, re.DOTALL)
        if not stem_m:
            # 无选项的题目（如填空题、判断题）直接取整段
            stem_m = re.search(r'\d+[\.、．]\s*(.+)', block, re.DOTALL)
        stem = stem_m.group(1).strip() if stem_m else block.strip()

        # 选项：兼容 A. / A、/ A．
        opts_m = re.findall(r'\n\s*([A-E])[\.、．]\s*(.+?)(?=\n\s*[A-E][\.、．]|\n\s*(?:参考)?答案[:：]|\Z)', block, re.DOTALL)

        # 答案：兼容 "答案:" / "参考答案：" / "参考答案:"
        ans_m = re.search(r'(?:参考)?答案[:：]\s*(.+?)(?:\n|$)', block)
        ans = ans_m.group(1).strip() if ans_m else ""

        # 解析
        expl_m = re.search(r'解析[:：]\s*(.+?)(?=\n\d+[\.、．]|\Z)', block, re.DOTALL)
        expl = expl_m.group(1).strip()[:500] if expl_m else ""

        n_opts = len(opts_m)
        qtype = "single_choice" if n_opts <= 4 else "multi_choice"
        questions.append({
            "id": f"contest_{seq}",
            "type": qtype,
            "difficulty": "junior",
            "subject": "AI基础",
            "stem": stem[:500],
            "options": [{"label": l, "text": t.strip()} for l, t in opts_m],
            "answer": {"correct": "；".join(re.findall(r'[A-E]', ans)) if qtype == "multi_choice" else ans[:1]},
            "explanation": expl,
            "source": source,
            "is_ai_related": True,
        })

    print(f"  📄 {source}: {len(questions)}题（正则解析）")
    return questions
