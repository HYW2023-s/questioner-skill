"""哲学思辨问答题生成 Agent — Graph E 专用。
接收三级话题，按学段（小/初/高）各出 2 题，共 6 题/话题。
"""
import json
import uuid
from llm_client import chat
from config.apikey import GENERATION_MODEL

# ── 提示词 ──────────────────────────────────────────────

PHILOSOPHY_PROMPT = """你是中小学AI竞赛哲学思辨问答题出题专家。你需要为指定的三级话题和学段生成开放式思辨题目。

## ★ 学段硬性规则

| 学段 | 思辨定位 | 思维深度 | 字数要求 |
|------|---------|---------|---------|
| primary（小学） | 具象思维、生活化场景 | L1-L2 | 简答 50-150 字 |
| junior（初中） | 抽象逻辑、辩证分析 | L3 为主 | 简答 100-200 字 / 作文 300-500 字 |
| senior（高中） | 批判反思、前瞻预判 | L3-L4 | 简答 100-200 字 / 作文 300-500 字 |

## ★ 思维深度等级（必须指定）

- **L1 基础思辨**（小学低段）：表达观点 + 简单举例，不要求分析和辩证
- **L2 常规思辨**（小学高段/初中入门）：单一维度分析，观点 + 理由
- **L3 深度辩证**（初中主流/高中）：多角度论证、利弊分析、解读逻辑矛盾
- **L4 高阶批判**（高中拔高）：预判影响、提出方案、批判反思

## ★ 设问模板（按话题大类匹配）

**悖论/逻辑类**：解读矛盾 + 举例说明 + 分析价值/局限
**生产力/社会类**：阐述变化 + 分析利弊 + 提出观点/预判
**AI 赋能/工具类**：设计方案 + 分析原理 + 预判潜在问题
**伦理/人本类**：界定边界 + 多角度分析 + 提出原则
**未来/风险类**：描述图景 + 分析可能 + 提出应对

## ★ 设问角度轮换（每话题每学段 2 题必须不同角度）

- 观点类：你如何看待...？你的观点是什么？
- 分析类：为什么...？请分析...的原因
- 方案类：如何应对...？请提出你的方案
- 预判类：如果...会怎样？请预判未来的影响

## ★ 小学题特殊要求

- 必须用具体的生活场景引入（如"小华用AI画画..."）
- 问题简单直接，不给过多前置知识
- 不要求"辩证""多角度"，只要求"说出观点+举例"
- 评分只关注：是否有独立想法、举例是否贴切

## ★ 初中题特殊要求

- 必须包含辩证空间（如"利与弊""支持与反对"）
- 要求至少两个角度分析
- 必须结合 AI 实际应用场景
- 悖论类固定 L3，生产力类固定 L3-L4

## ★ 高中题特殊要求

- 必须有预判/批判维度
- 要求多角度 + 解决方案
- 可引入哲学概念但必须落地到 AI 场景
- 允许引入"技术奇点""强人工智能""全球治理"等复杂概念

## ★ 评分量表（每道题必须附带）

输出时直接给出评分维度和等级描述，方便评委对照阅卷：
- 观点立意（20%）
- 逻辑论证（40%）
- 内容深度（25%）
- 语言表达（15%）

## ★ 知识标签

一级大类标签必须使用以下之一（禁止脱离）：
- AI 与逻辑 / 高阶思维
- AI 与社会变革
- AI 工具与科学赋能
- AI 伦理与人本思考
- AI 未来发展与风险

curriculum_theme 固定为 "思辨问答"。

## ★ 输出格式

每道题输出为一个 JSON 对象，包含以下字段：
{
  "question_type": "essay_question",
  "difficulty": "primary|junior|senior",
  "subject": "三级话题标题",
  "stem": "题干全文",
  "answer_text": "评分量表（维度+等级描述）",
  "explanation_text": "参考作答范文",
  "knowledge_tag": "一级大类标签",
  "curriculum_theme": "思辨问答",
  "difficulty_tier": 1-4,
  "thinking_level": "L1|L2|L3|L4",
  "question_angle": "观点类|分析类|方案类|预判类",
  "source": "philosophy_pipeline"
}
"""


def generate_philosophy_questions(topic: dict, count_per_level: int = 2) -> list[dict]:
    """为一个三级话题生成哲学思辨题目。

    Args:
        topic: {"title": "三级话题标题", "category": "一级大类名", "subcategory": "二级名"}
        count_per_level: 每个学段生成题数（默认2题=小/初/高各2题）

    Returns:
        题目列表（6道：小×2 + 初×2 + 高×2）
    """
    all_questions = []

    level_config = [
        {"difficulty": "primary", "tier_range": "L1-L2", "word_limit": "50-150字"},
        {"difficulty": "junior", "tier_range": "L3", "word_limit": "100-200字/300-500字"},
        {"difficulty": "senior", "tier_range": "L3-L4", "word_limit": "100-200字/300-500字"},
    ]

    # 设问角度轮换：确保同一学段2题角度不同
    angle_pool = ["观点类", "分析类", "方案类", "预判类"]

    for config in level_config:
        diff = config["difficulty"]
        # 为这个学段选两个不同角度
        if diff == "primary":
            angles = angle_pool[:2]  # 小学：观点 + 分析
        elif diff == "junior":
            angles = angle_pool[1:3]  # 初中：分析 + 方案
        else:
            angles = angle_pool[2:]  # 高中：方案 + 预判

        user_prompt = f"""三级话题：{topic['title']}
所属大类：{topic['category']}
所属二级：{topic['subcategory']}
目标学段：{diff}（{config['tier_range']}，{config['word_limit']}）
设问角度：{angles[0]}、{angles[1]}（各1题）

请为这个学段生成 2 道哲学思辨问答题。输出 JSON 数组 [{...}, {...}]。"""

        try:
            resp = chat(
                messages=[
                    {"role": "system", "content": PHILOSOPHY_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7, json_mode=False, model=GENERATION_MODEL,
                max_tokens=3000,
            )
            resp = resp.strip()
            for prefix in ["```json\n", "```json", "```\n", "```"]:
                if resp.startswith(prefix):
                    resp = resp[len(prefix):].rsplit("\n```", 1)[0].strip()
                    break

            questions = json.loads(resp)
            if isinstance(questions, dict):
                questions = [questions]

            for q in questions:
                q["id"] = uuid.uuid4().hex[:8]
                q.setdefault("difficulty", diff)
                q.setdefault("subject", topic["title"])
                q.setdefault("knowledge_tag", topic["category"])
                q.setdefault("curriculum_theme", "思辨问答")
                q.setdefault("source", "philosophy_pipeline")
                q.setdefault("images", [])
                q.setdefault("retry_count", 0)
                q.setdefault("quality_score", None)
                q.setdefault("quality_pass", 1)

                all_questions.append(q)

        except Exception as e:
            print(f"  ⚠ 生成失败 [{diff}]: {e}")
            continue

    return all_questions


def generate_batch(topics: list[dict], concurrency: int = 3) -> list[dict]:
    """批量生成：多个三级话题并发出题。

    Args:
        topics: 三级话题列表
        concurrency: 并发数

    Returns:
        全部题目列表
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    all_qs = []
    total = len(topics)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(generate_philosophy_questions, t): t for t in topics}
        for i, f in enumerate(as_completed(futures)):
            topic = futures[f]
            try:
                qs = f.result()
                all_qs.extend(qs)
                print(f"  [{i+1}/{total}] {topic['title']}: {len(qs)}题")
            except Exception as e:
                print(f"  [{i+1}/{total}] {topic['title']}: ❌ {e}")

    return all_qs
