"""Excel 题目导入 Agent：解析 xlsx 文件，转为内部统一题目格式。"""
import json
import re
import uuid
import zipfile
import xml.etree.ElementTree as ET
from typing import Optional

# Excel 题型 → 内部题型映射
TYPE_MAP = {
    "单选题": "single_choice",
    "多选题": "multi_choice",
    "填空题": "fill_blank",
    "判断题": "true_false",
    "连线题": "matching",
    "编程题": None,  # 跳过
}

# Excel 难度 → 内部难度映射
DIFFICULTY_MAP = {
    "1": "primary",
    "2": "junior",
    "3": "senior",
    "4": "senior",
    "5": "senior",
}


def parse_xlsx(filepath: str) -> list[dict]:
    """解析 xlsx 文件，返回原始行数据（列名→值）。"""
    with zipfile.ZipFile(filepath) as z:
        with z.open("xl/sharedStrings.xml") as f:
            tree = ET.parse(f)
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        si_elements = tree.findall(f".//{ns}si")
        rebuilt = []
        for si in si_elements:
            parts = si.findall(f".//{ns}t")
            rebuilt.append("".join(t.text or "" for t in parts))

        with z.open("xl/worksheets/sheet1.xml") as f:
            tree = ET.parse(f)
        rows_elem = tree.findall(f".//{ns}row")

    headers = None
    all_rows = []
    for row in rows_elem:
        cells = row.findall(f"{ns}c")
        row_dict = {}
        for c in cells:
            ref = c.get("r")
            col = "".join(ch for ch in ref if ch.isalpha())
            t = c.get("t", "")
            val_elem = c.find(f"{ns}v")
            if t == "s" and val_elem is not None and val_elem.text:
                idx = int(val_elem.text)
                val = rebuilt[idx] if idx < len(rebuilt) else ""
            elif val_elem is not None:
                val = val_elem.text or ""
            else:
                val = ""
            row_dict[col] = val
        if headers is None:
            headers = {col: val for col, val in row_dict.items()}
        else:
            for h in headers:
                row_dict.setdefault(h, "")
            all_rows.append(row_dict)
    return all_rows


def _make_question_id(seq: str, qtype: str) -> str:
    """基于序号和题型生成稳定的 question ID。"""
    return uuid.uuid4().hex[:8]


def _convert_options(qtype: str, stem: str, answer: str) -> tuple[list[dict] | None, str]:
    """尝试从题干文本中提取选项。如果已有 ABCD 标记的选项则提取，否则返回 None。"""
    if qtype not in ("single_choice", "multi_choice"):
        return None, stem

    # 检查题干中是否包含选项标记（大小写不敏感）
    labels = ["A", "B", "C", "D", "E", "F", "G"]
    seps = ["、", ".", "）", ")"]
    all_markers = [f"{l}{s}" for l in labels for s in seps]

    stem_check = stem
    found_markers = [m for m in all_markers if m in stem_check or m.lower() in stem_check or m.upper() in stem_check]
    if len(found_markers) < 2:
        return None, stem

    # 找到第一个选项标记的位置，切分出题干和选项部分
    first_pos = len(stem)
    for m in found_markers:
        for candidate in (m, m.lower(), m.upper()):
            p = stem.rfind(candidate) if candidate != m else stem.find(candidate)
            if candidate != m:
                p = stem.find(candidate)
            if p != -1 and p < first_pos:
                first_pos = p
    # 查找所有可能的 marker 实际位置
    def _find_earliest(s, markers):
        best_pos = len(s)
        best_marker = None
        for m in markers:
            for variant in (m, m.upper()):
                p = s.find(variant)
                if p != -1 and p < best_pos:
                    best_pos = p
                    best_marker = variant
        return best_pos, best_marker

    first_pos, _ = _find_earliest(stem, found_markers)
    if first_pos >= len(stem):
        return None, stem

    clean_stem = stem[:first_pos].strip()
    options_part = stem[first_pos:]

    # 从选项部分依次提取每个选项
    options = []
    remaining = options_part.lstrip()
    for label in labels:
        matched = False
        for sep in seps:
            marker = f"{label}{sep}"
            marker_upper = f"{label.upper()}{sep}"
            # Try both original case and uppercase
            for try_marker in (marker, marker_upper):
                if remaining.startswith(try_marker):
                    matched = True
                    after_marker = remaining[len(try_marker):]
                    # 找下一个选项标记
                    next_markers = [f"{nl}{ns}" for nl in labels[labels.index(label) + 1:] for ns in seps]
                    next_markers_upper = [m.upper() for m in next_markers]
                    next_pos, _ = _find_earliest(after_marker, next_markers + next_markers_upper)
                    opt_text = after_marker[:next_pos].strip()
                    remaining = after_marker[next_pos:]
                    options.append({"label": label, "text": opt_text})
                    break
            if matched:
                break
        if not matched:
            break

    return (options if len(options) >= 2 else None), clean_stem


def import_excel_questions(filepath: str, skip_types: tuple[str, ...] = ("编程题",)) -> list[dict]:
    """Excel 题目导入 Agent：解析 xlsx 并转为内部统一题目格式。

    返回 [{id, type, difficulty, subject, content, answer, explanation, source, knowledge_points, excel_meta}]
    """
    raw_rows = parse_xlsx(filepath)
    questions = []
    skipped = []

    for row in raw_rows:
        excel_type = row.get("D", "").strip()
        if not excel_type:
            continue

        internal_type = TYPE_MAP.get(excel_type)
        if internal_type is None:
            skipped.append(row.get("A", "?"))
            continue

        raw_difficulty = row.get("E", "1").strip()
        difficulty = DIFFICULTY_MAP.get(raw_difficulty, "junior")

        stem = row.get("B", "").strip()
        answer_text = row.get("C", "").strip()
        knowledge = row.get("G", "").strip()
        source = row.get("H", "").strip()
        seq = row.get("A", "0")

        options, clean_stem = _convert_options(internal_type, stem, answer_text)

        answer = _build_answer(internal_type, answer_text, options)

        content = {"stem": clean_stem}
        if options:
            content["options"] = options

        q = {
            "id": _make_question_id(seq, internal_type),
            "type": internal_type,
            "difficulty": difficulty,
            "subject": knowledge,
            "knowledge_points": [knowledge] if knowledge else [],
            "source": source,
            "content": content,
            "answer": answer,
            "explanation": "",
            "images": [],
            "quality_score": None,
            "retry_count": 0,
            "excel_meta": {
                "seq": seq,
                "excel_type": excel_type,
                "excel_difficulty": raw_difficulty,
                "stem_raw": stem,
                "answer_raw": answer_text,
            },
        }
        questions.append(q)

    print(f"📥 Excel 导入: {len(questions)} 题 ({len(skipped)} 跳过: {set(skipped)})")
    return questions


def _build_answer(qtype: str, answer_text: str, options: list[dict] | None) -> dict:
    """根据题型和答案文本构建 answer 字段。"""
    if qtype == "single_choice":
        correct = answer_text.strip().upper()
        if correct and correct[0] in "ABCDEF":
            return {"correct": correct[0]}
        return {"correct": answer_text}

    if qtype == "multi_choice":
        # 提取所有大写字母
        letters = [ch for ch in answer_text.upper() if ch in "ABCDEF"]
        return {"correct": list(dict.fromkeys(letters))} if letters else {"correct": []}

    if qtype == "fill_blank":
        # 尝试按 ；、换行 分割多个填空答案
        parts = [p.strip() for p in answer_text.replace("\n", "；").replace("、", "；").split("；") if p.strip()]
        return {"blanks": parts} if parts else {"blanks": [answer_text]}

    if qtype == "true_false":
        t = answer_text.strip()
        return {"correct": t in ("True", "true", "对", "正确", "√", "T", "TRUE", "1", "✔", "✓")}

    if qtype == "matching":
        return _parse_matching_answer(answer_text)

    return {"raw": answer_text}


def _parse_matching_answer(answer_text: str) -> dict:
    """解析连线题答案，支持多种格式。"""
    circled_map = {
        "①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5,
        "⑥": 6, "⑦": 7, "⑧": 8, "⑨": 9, "⑩": 10,
    }

    text = answer_text.strip()
    if not text:
        return {"matches": [], "raw": answer_text}

    # 先按行拆分
    lines = text.replace("\r", "").split("\n")
    # 如果只有一行，按逗号拆分
    if len(lines) == 1 and "," in text:
        lines = [p.strip() for p in text.split(",") if p.strip()]

    matches = []
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # 使用正则找到所有 [字母]-[数字或圈号] 或 [数字或圈号]-[字母] 的组合
        pair_pattern = re.compile(
            r'([A-Za-z])\s*[-—]\s*([①-⑩\d]+)|'
            r'([①-⑩\d]+)\s*[-—]\s*([A-Za-z])'
        )
        found = pair_pattern.findall(line)

        if found:
            for g in found:
                if g[0] and g[1]:  # 字母-数字 格式
                    letter = g[0].upper()
                    num = _parse_left_number(g[1].strip(), circled_map)
                    matches.append({"left": num, "right": ord(letter) - 65})
                elif g[2] and g[3]:  # 数字-字母 格式
                    num = _parse_left_number(g[2].strip(), circled_map)
                    letter = g[3].upper()
                    matches.append({"left": num, "right": ord(letter) - 65})
        else:
            # 对整行做简单空格分割再尝试
            parts = line.split()
            parts = [p.strip(" ,") for p in parts if p.strip(" ,")]
            if len(parts) == 3 and parts[1] in ("-", "—", "—"):
                left_str, _, right_str = parts
                _add_pair(left_str, right_str, circled_map, matches)

    return {"matches": matches} if matches else {"matches": [], "raw": answer_text}


def _add_pair(left_str: str, right_str: str, circled_map: dict, matches: list):
    """向 matches 列表添加一个连线配对。"""
    left_is_letter = left_str and left_str[0].upper() in "ABCDEFGHIJ"
    right_is_letter = right_str and right_str[0].upper() in "ABCDEFGHIJ"

    if left_is_letter and not right_is_letter:
        letter = left_str[0].upper()
        num = _parse_left_number(right_str, circled_map)
        matches.append({"left": num, "right": ord(letter) - 65})
    elif not left_is_letter and right_is_letter:
        num = _parse_left_number(left_str, circled_map)
        letter = right_str[0].upper()
        matches.append({"left": num, "right": ord(letter) - 65})


def _parse_left_number(s: str, circled_map: dict) -> int | None:
    """解析左侧数字：①→1, 1→1, 1.→1"""
    s = s.strip().rstrip(".")
    # 圈号（优先检查，避免 isdigit 对 ① 误判）
    if s in circled_map:
        return circled_map[s] - 1  # 0-indexed
    if s and s[0] in circled_map:
        return circled_map[s[0]] - 1
    # 纯数字
    if s.isdigit():
        return int(s) - 1
    # 可能是 "1" 后面跟了别的字符
    if s and s[0].isdigit() and s[0].isascii():
        return int(s[0]) - 1
    return None

    return {"raw": answer_text}
