"""驳回题目 Excel 处理器：解析驳回明细 Excel，输出结构化题目列表。

解析"驳回题目明细"格式的 Excel：
  A=题号ID  B=原题型(中文)  C=原难度(中文)  D=主题  E=来源
  F=驳回原因  G=题干  H=选项  I=答案  J=解析

输出符合内部题目格式的 list[dict]。
"""

import json
import openpyxl

TYPE_MAP = {
    "单选题": "single_choice",
    "多选题": "multi_choice",
    "填空题": "fill_blank",
    "判断题": "true_false",
    "连线题": "matching",
    "仿真题": "simulation",
}

DIFF_MAP = {
    "小学": "primary",
    "初中": "junior",
    "高中": "senior",
}


def _clean(val) -> str:
    """清洗单元格值：None → '', 'NULL' → '', strip。"""
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s.upper() == "NULL" else s


def parse_rejected_excel(filepath: str) -> list[dict]:
    """解析驳回题目 Excel，返回结构化题目列表。

    自动检测列映射（根据 header 行内容），支持两种格式：
    - 驳回题目明细（题号ID/原题型/原难度/...）
    - Excel 导入格式（序号/题干/答案/题型/难度/...），委托 excel_importer

    返回: [{id, type, difficulty, subject, source, stem,
            options_text, answer_text, explanation_text, suggestion}]
    """
    wb = openpyxl.load_workbook(filepath)
    ws = None

    # 找到题目明细 sheet
    for name in ("驳回题目明细", "Sheet2"):
        if name in wb.sheetnames:
            ws = wb[name]
            break
    if ws is None:
        ws = wb[wb.sheetnames[-1]]

    # 读取 header
    col_map = {}
    header_row = 1
    for col in range(1, ws.max_column + 1):
        hval = str(ws.cell(row=1, column=col).value or "").strip()
        col_letter = chr(64 + col)
        if "题号" in hval or hval == "ID":
            col_map["id"] = col
        elif "题型" in hval:
            col_map["type"] = col
        elif "难度" in hval:
            col_map["difficulty"] = col
        elif "主题" in hval or "知识点" in hval:
            col_map["subject"] = col
        elif hval == "来源" or "来源" in hval:
            col_map["source"] = col
        elif "原因" in hval or "建议" in hval:
            col_map["suggestion"] = col
        elif "题干" in hval:
            col_map["stem"] = col
        elif "选项" in hval:
            col_map["options_text"] = col
        elif "答案" in hval:
            col_map["answer_text"] = col
        elif "解析" in hval:
            col_map["explanation_text"] = col

    # 确保有 id 列
    if "id" not in col_map:
        raise ValueError(f"找不到题号ID列，header: {[ws.cell(row=1, column=c).value for c in range(1, ws.max_column+1)]}")

    questions = []
    for row_num in range(2, ws.max_row + 1):
        qid = _clean(ws.cell(row=row_num, column=col_map.get("id", 1)).value)
        if not qid:
            continue

        type_cn = _clean(ws.cell(row=row_num, column=col_map.get("type", 2)).value)
        diff_cn = _clean(ws.cell(row=row_num, column=col_map.get("difficulty", 3)).value)
        subject = _clean(ws.cell(row=row_num, column=col_map.get("subject", 4)).value)
        source = _clean(ws.cell(row=row_num, column=col_map.get("source", 5)).value)
        suggestion = _clean(ws.cell(row=row_num, column=col_map.get("suggestion", 6)).value)
        stem = _clean(ws.cell(row=row_num, column=col_map.get("stem", 7)).value)
        options_text = _clean(ws.cell(row=row_num, column=col_map.get("options_text", 8)).value)
        answer_text = _clean(ws.cell(row=row_num, column=col_map.get("answer_text", 9)).value)
        explanation_text = _clean(ws.cell(row=row_num, column=col_map.get("explanation_text", 10)).value)

        questions.append({
            "id": qid,
            "type": TYPE_MAP.get(type_cn, "single_choice"),
            "difficulty": DIFF_MAP.get(diff_cn, "junior"),
            "subject": subject,
            "source": source,
            "suggestion": suggestion,
            "stem": stem,
            "options_text": options_text,
            "answer_text": answer_text,
            "explanation_text": explanation_text,
        })

    wb.close()
    print(f"📥 Excel 解析: {len(questions)} 道驳回题目")
    return questions


def parse_answer(answer_text: str, qtype: str) -> dict:
    """根据题型构建 answer 字段。"""
    if qtype == "single_choice":
        return {"correct": answer_text.strip().upper()[:1] if answer_text else ""}
    if qtype == "multi_choice":
        letters = [ch for ch in answer_text.upper() if ch in "ABCDEF"]
        return {"correct": list(dict.fromkeys(letters))} if letters else {"correct": []}
    if qtype == "fill_blank":
        parts = [p.strip() for p in answer_text.replace("\n", "；").split("；") if p.strip()]
        return {"blanks": parts} if parts else {"blanks": [answer_text]}
    if qtype == "true_false":
        t = answer_text.strip()
        return {"correct": t in ("True", "true", "对", "正确", "√", "T", "TRUE", "1", "✔", "✓")}
    if qtype == "matching":
        return {"raw": answer_text}
    return {"raw": answer_text}


def build_full_question(row: dict) -> dict:
    """将驳回题目的原始数据构建为完整的内部题目格式。"""
    options = None
    opts_text = row.get("options_text", "")
    if opts_text:
        try:
            opts = json.loads(opts_text)
            if not isinstance(opts, list):
                opts = None
        except (json.JSONDecodeError, TypeError):
            pass

    answer = parse_answer(row.get("answer_text", ""), row["type"])

    content = {"stem": row["stem"]}
    if options:
        content["options"] = options

    return {
        "id": row["id"],
        "type": row["type"],
        "difficulty": row["difficulty"],
        "subject": row["subject"],
        "source": row["source"],
        "content": content,
        "answer": answer,
        "explanation": row.get("explanation_text", ""),
        "images": [],
        "quality_score": None,
        "retry_count": 0,
        "knowledge_points": [row["subject"]] if row["subject"] else [],
        "suggestion": row.get("suggestion", ""),
    }
