#!/usr/bin/env python3
"""Questioner Skill — 出题入口脚本。

从 skill 配置文件（~/.claude/questioner/config.json）读取 API Key，
调用 questioner 出题引擎，输出题目到 JSON/Markdown 文件。

用法：
    python scripts/run_pipeline.py --request "出5道机器学习选择题" --mode auto
    python scripts/run_pipeline.py --request "出题" --files "知识点.md" --mode knowledge
    python scripts/run_pipeline.py --request "出题" --mode textbook --files "教材.pdf"
    python scripts/run_pipeline.py --request "改写题库" --mode rewrite --files "题库.xlsx"
"""

import argparse
import json
import os
import sys
from pathlib import Path


# === 1. 定位项目根目录 ===
SKILL_DIR = Path(__file__).resolve().parent.parent  # questioner-skill/
QUESTIONER_DIR = SKILL_DIR / "questioner"

if not QUESTIONER_DIR.exists():
    print(f"错误：找不到 questioner 引擎目录 {QUESTIONER_DIR}")
    print("请确保 questioner-skill/ 目录完整，包含 questioner/ 子目录")
    sys.exit(1)

sys.path.insert(0, str(SKILL_DIR))
sys.path.insert(0, str(QUESTIONER_DIR))


# === 2. 加载配置文件 ===
def load_config() -> dict:
    """加载配置文件，优先级：环境变量 > config.json > 默认值。"""
    config_paths = [
        Path.home() / ".claude" / "questioner" / "config.json",
        SKILL_DIR / "scripts" / "config_template.json",
    ]

    config = {}
    for config_path in config_paths:
        if config_path.exists():
            try:
                with open(config_path) as f:
                    loaded = json.load(f)
                config.update({k: v for k, v in loaded.items() if v})
            except (json.JSONDecodeError, IOError) as e:
                print(f"警告：无法解析配置文件 {config_path}: {e}")

    # 环境变量覆盖
    env_mapping = {
        "deepseek_api_key": "DEEPSEEK_API_KEY",
        "bailian_api_key": "DASHSCOPE_API_KEY",
        "mysql_host": "MYSQL_HOST",
        "mysql_port": "MYSQL_PORT",
        "mysql_user": "MYSQL_USER",
        "mysql_password": "MYSQL_PASSWORD",
        "mysql_database": "MYSQL_DATABASE",
    }
    for config_key, env_var in env_mapping.items():
        env_val = os.environ.get(env_var)
        if env_val:
            config[config_key] = env_val

    return config


def validate_config(config: dict) -> bool:
    """检查配置是否满足最低要求。"""
    if not config.get("deepseek_api_key"):
        print("=" * 60)
        print("❌ 错误：未配置 API Key")
        print()
        print("请先创建配置文件：")
        print(f"  cp scripts/config_template.json ~/.claude/questioner/config.json")
        print()
        print("然后编辑配置文件，填入你的 DeepSeek API Key：")
        print(f"  nano ~/.claude/questioner/config.json")
        print()
        print("获取 API Key：https://platform.deepseek.com/api_keys")
        print("=" * 60)
        return False
    return True


def setup_config_env(config: dict) -> None:
    """将配置写入环境变量，供 questioner 模块读取。"""
    os.environ.setdefault("DEEPSEEK_API_KEY", config.get("deepseek_api_key", ""))
    os.environ.setdefault("DASHSCOPE_API_KEY", config.get("bailian_api_key", ""))
    if config.get("mysql_host"):
        os.environ.setdefault("MYSQL_HOST", config["mysql_host"])
        os.environ.setdefault("MYSQL_PORT", str(config.get("mysql_port", 3306)))
        os.environ.setdefault("MYSQL_USER", config.get("mysql_user", "root"))
        os.environ.setdefault("MYSQL_PASSWORD", config.get("mysql_password", ""))
        os.environ.setdefault("MYSQL_DATABASE", config.get("mysql_database", "questioner"))


# === 3. 文件输出模式（无 MySQL） ===
def save_output_json(questions: list, output_dir: Path, batch_id: str) -> Path:
    """将题目保存为 JSON 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"questions_{batch_id}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)
    return output_path


def _norm_question(q: dict) -> dict:
    """把管线 state 中的题目（生成器格式：type/content.stem/answer dict）
    归一化为渲染用的扁平结构。兼容 DB 行格式（question_type/stem/options_text）。"""
    content = q.get("content") if isinstance(q.get("content"), dict) else {}
    qtype = q.get("question_type") or q.get("type", "")
    stem = q.get("stem") or content.get("stem") or content.get("background", "")
    options = content.get("options") or q.get("options") or []

    # 答案：dict（{"correct": "A"} / {"blanks": [...]}）→ 可读文本
    answer = q.get("answer_text") or q.get("answer", "")
    if isinstance(answer, dict):
        if "correct" in answer:
            v = answer["correct"]
            answer = "、".join(str(x) for x in v) if isinstance(v, list) else str(v)
        elif "blanks" in answer:
            answer = "；".join(str(b) for b in answer["blanks"])
        elif "matches" in answer:
            answer = "；".join(f"({m.get('left','?')},{m.get('right','?')})" for m in answer["matches"])
        else:
            answer = json.dumps(answer, ensure_ascii=False)[:300]
    elif isinstance(answer, bool):
        answer = "True" if answer else "False"

    explanation = q.get("explanation") or q.get("explanation_text") or content.get("explanation", "")
    return {"qtype": qtype, "stem": stem, "options": options,
            "answer": answer, "explanation": explanation,
            "difficulty": q.get("difficulty", "")}


def save_output_markdown(questions: list, output_dir: Path, batch_id: str, subject: str) -> Path:
    """将题目保存为可读的 Markdown 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"questions_{batch_id}.md"

    qtype_labels = {
        "single_choice": "单选题",
        "multi_choice": "多选题",
        "true_false": "判断题",
        "fill_blank": "填空题",
        "matching": "配对题",
        "simulation": "仿真题",
        "essay_question": "问答题",
    }

    lines = [
        f"# {subject} — 出题结果",
        f"",
        f"- 批次：{batch_id}",
        f"- 总数：{len(questions)} 题",
        f"",
        "---",
        "",
    ]

    for i, raw in enumerate(questions):
        q = _norm_question(raw)
        qtype = qtype_labels.get(q["qtype"], q["qtype"])
        difficulty_labels = {"primary": "小学", "junior": "初中", "senior": "高中"}
        difficulty = difficulty_labels.get(q["difficulty"], q["difficulty"])

        lines.extend([
            f"## 第 {i+1} 题 — {qtype}（{difficulty}）",
            "",
            f"**题干**：{q['stem']}",
        ])

        if q["options"]:
            lines.append("")
            for opt in q["options"]:
                if isinstance(opt, dict):
                    lines.append(f"- {opt.get('label', '')}. {opt.get('text', '')}")
                else:
                    lines.append(f"- {opt}")

        if q["answer"]:
            lines.extend(["", f"**答案**：{q['answer']}"])

        if q["explanation"]:
            lines.extend(["", f"**解析**：{q['explanation']}"])

        lines.extend(["", "---", ""])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return output_path


# === 4. 主入口 ===
def main():
    parser = argparse.ArgumentParser(
        description="Questioner Skill — 自动出题入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--request", "-r",
        required=True,
        help="出题需求描述（如 '出5道机器学习选择题'）",
    )
    parser.add_argument(
        "--mode", "-m",
        default="auto",
        choices=["auto", "textbook", "knowledge", "rewrite", "reject", "philosophy"],
        help="出题模式（默认 auto 自动检测）",
    )
    parser.add_argument(
        "--files", "-f",
        nargs="*",
        default=[],
        help="输入文件路径列表",
    )
    parser.add_argument(
        "--subject", "-s",
        default="",
        help="学科/主题名称（用于输出文件命名，默认从 request 提取）",
    )
    parser.add_argument(
        "--count", "-c",
        type=int,
        default=0,
        help="目标题数（默认系统自动决定）",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="",
        help="输出目录（默认从配置读取或 ./output）",
    )

    args = parser.parse_args()

    # 加载配置
    config = load_config()
    if not validate_config(config):
        sys.exit(1)

    setup_config_env(config)

    # 确定输出目录
    output_dir = Path(args.output_dir or config.get("output_dir", "./output"))
    if not output_dir.is_absolute():
        output_dir = SKILL_DIR / output_dir
    output_dir = output_dir.resolve()

    # 确定学科
    subject = args.subject or args.request[:30]

    # 数量控制：--count 直接作为引擎 limit 参数（textbook/knowledge=目标总题数，
    # reject=处理题数）。此前只把数字拼进 request 文本，引擎强制 45×知识点，提示无效。
    if args.count == 0:
        # 尝试从 request 中提取数字（"出5道"、"10个"）
        import re
        count_match = re.search(r'(\d+)\s*[道个题]', args.request)
        if count_match:
            args.count = int(count_match.group(1))

    print(f"📋 出题需求：{args.request}")
    print(f"🔧 出题模式：{args.mode}")
    print(f"📁 输入文件：{args.files or '无'}")
    print(f"📂 输出目录：{output_dir}")
    print(f"📝 学科/主题：{subject}")
    if args.count > 0:
        print(f"🔢 目标题数：{args.count}")
    print()

    # 导入并执行出题
    try:
        from orchestrator import run_pipeline
    except ImportError as e:
        print(f"❌ 无法导入 questioner 模块：{e}")
        print(f"   Python path: {sys.path[:3]}")
        print(f"   请确认 questioner/ 目录存在且依赖已安装：")
        print(f"   pip install langgraph pymysql pdfplumber python-docx")
        sys.exit(1)

    # 解析源文件路径
    source_files = []
    for fp in args.files:
        resolved = Path(fp)
        if not resolved.is_absolute():
            resolved = SKILL_DIR / resolved
        resolved = str(resolved.resolve())
        if os.path.exists(resolved):
            source_files.append(resolved)
        else:
            print(f"⚠️  文件不存在，跳过：{resolved}")

    try:
        state = run_pipeline(
            user_request=args.request,
            source_files=source_files if source_files else None,
            mode=args.mode,
            limit=args.count,
        )
    except Exception as e:
        print(f"❌ 出题执行失败：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 提取结果
    questions = state.get("generated_questions", [])
    batch_id = state.get("current_batch_id") or ""
    if not batch_id:
        # 无 MySQL / 未入库时用时间戳兜底，避免输出文件名为 questions_.json 相互覆盖
        import time
        batch_id = f"local_{time.strftime('%m%d%H%M%S')}"
    history = state.get("history", [])
    errors = state.get("errors", [])

    # 输出 JSON
    json_path = save_output_json(questions, output_dir, batch_id)
    print(f"✅ JSON 输出：{json_path}")

    # 输出 Markdown
    md_path = save_output_markdown(questions, output_dir, batch_id, subject)
    print(f"✅ Markdown 输出：{md_path}")

    # 统计摘要
    print()
    print("=" * 50)
    print(f"📊 出题完成")
    print(f"   模式：{args.mode}")
    print(f"   生成题数：{len(questions)}")
    print(f"   批次 ID：{batch_id}")
    print(f"   执行步骤：{' → '.join(history[-5:]) if history else '无'}")

    if errors:
        print(f"   ⚠️  错误：{len(errors)} 个")
        for err in errors[-3:]:
            print(f"      - {str(err)[:100]}")

    print("=" * 50)


if __name__ == "__main__":
    main()
