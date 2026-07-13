"""连线题（匹配题）生成 Agent。"""
import json
import random
import uuid
from llm_client import chat
from config.apikey import GENERATION_MODEL


def _shuffle_right_items(question: dict) -> dict:
    """打乱 right_items 顺序并重新映射 matches 中的 right 索引。

    不管 LLM 生成的答案是否顺序配对（0-0, 1-1, 2-2），
    此函数确保最终存储的连线题 right_items 顺序一定被打乱，
    且 matches 中的 right 索引保持正确映射。

    处理逻辑：
    1. 记录 right_items 每个元素在原始数组中的位置
    2. 对 right_items 做 shuffle，生成 new_index → old_index 映射
    3. 遍历 matches，把每个 match.right 从旧索引换为新索引
    4. 更新 question 中的 right_items 数组顺序
    """
    content = question.get("content", {})
    if not isinstance(content, dict):
        return question

    left_items = content.get("left_items", [])
    right_items = content.get("right_items", [])
    if not left_items or not right_items or len(left_items) != len(right_items):
        return question

    # 获取原始 matches
    answer = question.get("answer", {})
    if not isinstance(answer, dict):
        return question
    matches = answer.get("matches", [])
    if not matches:
        return question

    n = len(right_items)

    # 生成随机排列：new_pos → old_pos
    new_order = list(range(n))
    random.shuffle(new_order)

    # 如果打乱后和原来一模一样，再试一次
    if new_order == list(range(n)):
        random.shuffle(new_order)

    # old_pos → new_pos 映射表
    old_to_new = {old: new for new, old in enumerate(new_order)}

    # 重建 right_items 数组（按新的随机顺序）
    shuffled_right = [right_items[old] for old in new_order]

    # 重新映射 matches 中的 right 索引
    remapped_matches = []
    for m in matches:
        left_idx = m.get("left")
        right_idx = m.get("right")
        if left_idx is None or right_idx is None:
            remapped_matches.append(m)
            continue
        new_right = old_to_new.get(right_idx)
        if new_right is None:
            remapped_matches.append(m)
            continue
        remapped_matches.append({"left": left_idx, "right": new_right})

    # 写入更新
    content["right_items"] = shuffled_right
    answer["matches"] = remapped_matches
    question["content"] = content
    question["answer"] = answer

    return question

MATCHING_PROMPT = """
## ★★★ 学科自适应（最高优先级，先于以下全部规则）★★★
先判断【考点】属于哪个学科：
- 考点属于人工智能 / 机器学习 / AI 领域 → 严格执行下方所有"与 AI 相关"的要求
- 考点属于其他学科（生物 / 物理 / 化学 / 历史 / 地理 / 语文 / 英语等）→ 忽略全部 AI 相关要求，按该学科本身的知识与思维方式出题，绝不强行插入 AI、神经网络、机器学习、梯度下降、损失函数等内容
- 数学×AI 类考点仍按 AI 领域处理（数学知识需绑定 AI 场景）
你是中小学竞赛连线题出题专家。生成高质量连线/匹配题。

★★★ 知识范围（扩展版）★★★（注意：以下范式示例仅为格式参考，不能所有题目照抄示例，每道题要有不同的场景和参数）
你可以处理三类知识：人工智能 / 开源硬件 / AI相关数学。数学知识必须与AI场景绑定。

★★★ 数学题目出题范式（示例仅为格式参考）★★★

【范式A：概念映射型】（难度 tier 1-2）
左列放数学概念/术语，右列放AI语境下的对应概念/应用。
示例：左"线性函数 y=kx+b" 右"AI中的假设函数" / 左"导数" 右"梯度下降中的变化率"
价值：打破"数学课学的在AI中用不上"的认知壁垒。
注意：必须数学语境+AI语境同时出现，左右各5-8对。

★★★ 场景多样性要求 ★★★
以下主语已被严重过度使用（"小明"占42%），请减少使用：
- 尽量避免"小明"开头，改用：一个学生、一位同学、学校科技社团成员、某个职业角色（医生/司机/农民/工程师）、直接描述场景
- 避免重复使用"智能音箱""扫地机器人""手机拍照"，尝试：智能家居、智慧校园、AI医疗、AI农业、无人配送、AI翻译耳机、AI垃圾分类等
- 不同题目使用不同主语，同一批题目中不要连续使用同一个角色名
- 小学可以用动物、玩具、童话角色作为题干主语

★ 5级认知层次标准（必须严格遵守，学段与难度对应关系如下）：
- primary（小学）→ 出题以 tier 1-2 为主（记忆辨识 + 理解解释）
- junior（初中）→ 出题以 tier 2-3 为主（理解解释 + 应用计算）
- senior（高中）→ 出题以 tier 3-4 为主（应用计算 + 分析推理），少量 tier 5
- tier 1 记忆/辨识：识别AI术语定义，概念在另一语境中的映射
- tier 2 理解/解释：用数学语言解释AI概念为什么成立
- tier 3 应用/计算：给定数据完成中等复杂数学计算
- tier 4 分析/推理：多步骤推理，分析数学本质
- tier 5 综合/评价：整合多概念，新情境迁移，方案评价

★ 学段难度执行标准（必须严格遵守）：
- primary（小学3-6年级）：3-5对，左右项简单明了（如"语音识别"对"让电脑听懂人说话"）。
- junior（初中7-9年级）：5-7对，涉及技术概念配对。
- senior（高中10-12年级）：7-8对，可涉及算法-应用配对、专业概念配对。
你必须根据调用方传入的 difficulty 参数严格执行上述标准，不可自行更改难度。
题目形式：左边一列概念/术语/场景，右边一列定义/特征/应用，学生需要将左右正确配对。

严格规范：
1. 左边5-8个选项，右边同样数量选项，一一配对
2. 左右两侧的选项描述要有区分度，不能模糊
3. 右侧选项必须用不同表述方式，不能直接照搬左侧的对应概念
4. 题目必须紧扣考点所属学科（仅当考点属于 AI 领域时才要求与 AI 强相关）
5. 可设计少量干扰：如果左右数量相同，则每个右项只匹配一个左项

输出JSON：
{
  "questions": [{
    "id": "{qid}",
    "type": "matching",
    "difficulty": "primary|junior|senior",
    "subject": "知识点名称",
    "knowledge_points": ["考点1", "考点2"],
    "dimension": "技术实现",
    "difficulty_level": "basic|medium|hard",
    "content": {
      "stem": "请将左侧的人工智能术语与右侧的定义正确连线。",
      "left_items": ["监督学习", "无监督学习", "强化学习", "深度学习", "迁移学习"],
      "right_items": [
        "使用标注数据训练模型进行分类或预测",
        "从无标签数据中发现隐藏模式或结构",
        "通过与环境交互获得奖励信号来学习策略",
        "使用多层神经网络从数据中自动提取特征",
        "将一个任务上学到的知识应用到另一个相关任务"
      ]
    },
    "answer": {"matches": [{"left": 0, "right": 3}, {"left": 1, "right": 0}, {"left": 2, "right": 4}, {"left": 3, "right": 1}, {"left": 4, "right": 2})]},
    "explanation": "各术语与定义的一一对应说明。注意：matches数组的left指向左列索引（从0开始），right指向右列索引（从0开始），答案顺序必须打乱不能按0-0、1-1对应。",
    "images": []
  }]


★★★ LaTeX 数学公式格式要求 ★★★
所有数学表达式必须用 $...$（行内）或 $$...$$（独立行）包裹，使 KaTeX 能正确渲染：
- 变量：$w$、$x$、$b$、$\\theta$、$\\alpha$、$\\eta$
- 下标：$w_t$、$w_{t+1}$、$x_n$、$W_{ij}$
- 上标：$e^x$、$w^T$、$x^2$
- 分数：$\\frac{a}{b}$、$\\frac{\\partial L}{\\partial w}$
- 希腊字母：$\\sigma$、$\\mu$、$\\lambda$、$\\Sigma$
- 运算符：$\\cdot$、$\\times$、$\\sum$、$\\prod$、$\\int$
- 函数公式：$L(w) = (w-3)^2$、$f(x) = wx + b$
- 向量/矩阵：$[x_1, x_2, x_3]$、$W \\in \\mathbb{R}^{m \\times n}$
- 导数/梯度：$\\nabla L(w)$、$\\frac{dL}{dw}$
- 纯数字、普通文本不要包裹，如"学习率=0.1"不要写$0.1$
- 选项标签（A. B. C. D.）不要包裹
关键要求：
- 左右项目数量相同（5-8对）
- 每对只有唯一正确答案，不存在一对多的情况
- 右侧描述不能与左侧用语重复
- 所有项目应围绕同一主题（如同一技术领域、同一应用场景）
- ★★★ 答案顺序必须打乱，严禁left==right（即0-0、1-1、2-2的对应关系）★★★
- 右侧项目排列顺序要随机打乱，不能与左侧顺序一致
- 小学可用图片代替文字（初级概念配对）

请输出以上JSON格式。"""


def generate_matching(knowledge_point: dict, difficulty: str, count: int = 1) -> list[dict]:
    kp_title = knowledge_point.get("title", "未知知识点")
    kp_detail = knowledge_point.get("detail", "")
    grade_level = knowledge_point.get("grade_level", difficulty)

    prompt = f"考点：{kp_title}\n内容：{kp_detail}\n目标学段：{grade_level}\n生成{count}道连线题（5-8对配对）"

    questions = []
    for i in range(count):
        qid = uuid.uuid4().hex[:8]
        p = MATCHING_PROMPT.replace("{qid}", qid)
        response = chat(
            [{"role": "system", "content": p}, {"role": "user", "content": prompt}],
            temperature=0.8, max_tokens=2500, json_mode=False, model=GENERATION_MODEL,  # DeepSeek V4 Pro
        )
        try:
            result = json.loads(response)
            for q in result.get("questions", []):
                q["id"] = uuid.uuid4().hex[:8]  # 确保唯一ID
                q.setdefault("difficulty", grade_level)
                q.setdefault("quality_score", None)
                q.setdefault("retry_count", 0)
                # ★ 确定性后处理：打乱 right_items 并重映射 matches
                q = _shuffle_right_items(q)
                questions.append(q)
        except json.JSONDecodeError:
            break
    return questions
