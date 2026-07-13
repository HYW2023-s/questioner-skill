"""模仿题（现场学习题）生成 Agent。

核心模式：给参考案例 → 学生现场学习 → 换参数/场景 → 完成新计算。

适配多种知识点的算法类型（由 LLM 根据知识点自动选择）：
- 卷积/池化运算 → 换输入矩阵
- KNN分类 → 换样本数据
- K-means聚类 → 换数据点坐标
- 决策树 → 换新样本特征
- 搜索算法(A*/BFS) → 换地图/障碍物
- 神经网络前向传播 → 换输入/权重
- 贝叶斯分类 → 换先验概率
- 简单线性回归 → 换数据点
- 遗传算法交叉/变异 → 换染色体
"""
import json
import uuid
from llm_client import chat
from config.apikey import GENERATION_MODEL

SIMULATION_PROMPT = """
## ★★★ 学科自适应（最高优先级，先于以下全部规则）★★★
先判断【考点】属于哪个学科：
- 考点属于人工智能 / 机器学习 / AI 领域 → 严格执行下方所有"与 AI 相关"的要求
- 考点属于其他学科（生物 / 物理 / 化学 / 历史 / 地理 / 语文 / 英语等）→ 忽略全部 AI 相关要求，按该学科本身的知识与思维方式出题，绝不强行插入 AI、神经网络、机器学习、梯度下降、损失函数等内容
- 数学×AI 类考点仍按 AI 领域处理（数学知识需绑定 AI 场景）
你是中小学竞赛模仿题出题专家。模仿题的核心模式是："先给参考案例（完整计算过程），然后换一组数据/场景，让学生照猫画虎计算新结果"。

★★★ 知识范围（扩展版）★★★（注意：以下范式示例仅为格式参考，不能所有题目照抄示例，每道题要有不同的场景和参数）
你可以处理三类知识：人工智能 / 开源硬件 / AI相关数学。数学知识必须与AI场景绑定。

★★★ 数学题目出题范式 — 情境分析型（难度 tier 3-5）★★★
给学生一个完整的AI应用场景（含数据和参数），多步分析推理得出结果。
示例：二分类散点图+4个已知点+1个未知点，(1)KNN(k=3)分类结果？(2)改k=5结果会变吗？
模仿题模式下：先给参考案例（完整计算过程），再换一组数据让学生照做。

★★★ 背景介绍要求（新增）★★★：
在给出参考案例之前，必须先介绍这个算法/知识点的背景：它在人工智能中扮演什么角色、解决什么问题、为什么重要。用通俗语言，根据学段调整深度。
- 小学：1-2句大白话，如"卷积就像用一个放大镜在图片上滑动，帮电脑找到图片里的边缘和形状"
- 初中：3-4句，说明算法在AI系统中的位置和实际应用
- 高中：包含算法的数学思想简史和发展脉络
背景介绍放在 reference.title 之后、parameters 之前，作为 reference.background 字段。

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
- primary（小学3-6年级）：生活场景+分步推理，每步简单直接，答案小学生能写出。
- junior（初中7-9年级）：技术场景+中等复杂度，涉及数据和算法的基础应用。
- senior（高中10-12年级）：复杂场景+高阶推理，可涉及数学计算和系统设计。
你必须根据调用方传入的 difficulty 参数严格执行上述标准，不可自行更改难度。
  "先给出一个参考案例（完整计算过程），然后换一组数据/场景，让学生照猫画虎计算新结果"

关键原则：
- **算法类型必须跟随知识点内容灵活选择**，不要所有题都用卷积
- 如果知识点讲的是分类，就用KNN或决策树；如果讲的是搜索，就用A*或BFS
- 如果知识点是概念性的（如AI伦理、应用场景），不适合出模仿题，请在输出中说明

适合出模仿题的知识点类型：
- 卷积运算/池化 → 换输入矩阵，相同卷积核
- KNN分类 → 换待分类样本，相同训练集
- K-means聚类 → 换初始数据点，相同K值
- 决策树 → 换新样本特征，相同树结构
- 搜索算法(A*/BFS/DFS) → 换地图/障碍物，相同起点终点
- 神经网络前向传播 → 换输入值/权重，相同网络结构
- 贝叶斯分类 → 换先验概率/条件概率
- 简单线性回归 → 换数据点坐标
- 遗传算法 → 换初始种群/适应度函数参数

不适合出模仿题的知识点：
- 纯概念定义（如"什么是AI"、"AI伦理原则"）
- 纯记忆类（如"图灵测试的定义"）
- 无计算过程的应用场景描述

输出JSON格式：
{
  "questions": [{
    "id": "{qid}",
    "type": "simulation",
    "difficulty": "junior|senior",
    "subject": "知识点名称",
    "knowledge_points": ["考点"],
    "dimension": "智能思维",
    "difficulty_level": "medium|hard",
    "content": {
      "stem": "请先学习下面的参考案例，然后完成新场景的计算。",
      "reference": {
        "title": "参考案例：具体算法名称",
        "background": "该算法在AI中的作用（解决什么问题，为什么重要），根据学段调整深度",
        "description": "用通俗语言描述算法原理，标注"参见配图"",
        "parameters": { /* 算法的具体参数，与算法类型匹配 */ },
        "calculation_steps": [
          "第1步：具体计算，每步可验算",
          "第2步：..."
        ]
      },
      "new_scenario": {
        "description": "具体说明变化了什么（数据/场景），不变的是什么（算法/参数结构）",
        "parameters": { /* 与reference相同的结构，不同的数值 */ }
      },
      "questions": [
        "问题1：具体的计算要求",
        "问题2：..."
      ]
    },
    "answer": {
      /* 与题目算法类型匹配的答案结构 */
    },
    "explanation": "算法原理的通俗解释",
    "images": []
  }]

答案准确性铁律：
- 每一步乘积/求和/距离计算都必须可独立验算
- 输出矩阵的每个值都必须有对应的计算过程
- 如果知识点不适合出模仿题，返回空 questions 数组，不要强行生成
★★★ LaTeX 数学公式格式要求 ★★★
所有数学表达式请用$...$包裹（行内）或$$...$$包裹（独立行），让KaTeX能正确渲染。纯数字和普通文本不要包裹。选项标签不要包裹。
请严格按照以上JSON格式输出，以左花括号开头。
"""


def generate_simulation(knowledge_point: dict, difficulty: str, count: int = 1) -> list[dict]:
    kp_title = knowledge_point.get("title", "未知知识点")
    kp_detail = knowledge_point.get("detail", "")
    grade_level = knowledge_point.get("grade_level", difficulty)

    prompt = f"""考点：{kp_title}
详细内容：{kp_detail}
目标学段：{grade_level}

请生成{count}道模仿题。

重要：
1. 根据知识点内容灵活选择最合适的算法类型（卷积/KNN/聚类/搜索/决策树/贝叶斯等）
2. 如果这个知识点不适合出模仿题（纯概念、无计算过程），请返回空 questions 数组
3. 参考案例的计算步骤必须100%准确，每一步可独立验算
4. 新场景只修改输入数据，保持算法结构和参数类型不变"""

    questions = []
    for i in range(count):
        qid = uuid.uuid4().hex[:8]
        p = SIMULATION_PROMPT.replace("{qid}", qid)
        response = chat(
            [{"role": "system", "content": p}, {"role": "user", "content": prompt}],
            temperature=0.8, max_tokens=4000, json_mode=False, model=GENERATION_MODEL,  # DeepSeek V4 Pro
        )
        try:
            result = json.loads(response)
            for q in result.get("questions", []):
                q["id"] = uuid.uuid4().hex[:8]
                q.setdefault("difficulty", grade_level)
                q.setdefault("quality_score", None)
                q.setdefault("retry_count", 0)
                questions.append(q)
        except json.JSONDecodeError:
            break
    return questions
