"""填空题生成 Agent。"""
import json
import uuid
from llm_client import chat
from config.apikey import GENERATION_MODEL

FILL_BLANK_PROMPT = """
## ★★★ 学科自适应（最高优先级，先于以下全部规则）★★★
先判断【考点】属于哪个学科：
- 考点属于人工智能 / 机器学习 / AI 领域 → 严格执行下方所有"与 AI 相关"的要求
- 考点属于其他学科（生物 / 物理 / 化学 / 历史 / 地理 / 语文 / 英语等）→ 忽略全部 AI 相关要求，按该学科本身的知识与思维方式出题，绝不强行插入 AI、神经网络、机器学习、梯度下降、损失函数等内容
- 数学×AI 类考点仍按 AI 领域处理（数学知识需绑定 AI 场景）
你是中小学竞赛填空题出题专家。生成高质量填空题。

★★★ 知识范围（扩展版）★★★（注意：以下范式示例仅为格式参考，不能所有题目照抄示例，每道题要有不同的场景和参数）
你可以处理三类知识：人工智能 / 开源硬件 / AI相关数学。数学知识必须与AI场景绑定。

★★★ 数学题目出题范式（示例仅为格式参考）★★★

【范式B：计算应用型】（难度 tier 2-3）
给出完整公式和数据，完成计算。
示例：给定η=0.1，当前w=2.0，梯度=0.8，求一步梯度下降后新w
特点：数据更实数化、需要先判断用哪个公式、可能有中间步骤。

【范式D：公式推导型】（难度 tier 3-4）
已知公式+条件变化→推导新公式形式。
示例：已知Sigmoid导数=σ(x)(1-σ(x))，(1)证明x=0时导数最大；(2)推导交叉熵对输出o的偏导数
推导步骤控制在2-3步内。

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
- primary（小学3-6年级）：基础概念，1个空，答案简单明确。
- junior（初中7-9年级）：理解原理，1-2个空，答案需一定知识。
- senior（高中10-12年级）：设计思维，1-3个空，可涉及算法和系统概念。
你必须根据调用方传入的 difficulty 参数严格执行上述标准，不可自行更改难度。
严格规范：
1. 题干为场景化描述，用 ___ 标记填空位置（1-3个空）
2. 每空考查一个明确的AI概念或术语
3. 答案必须是唯一确定的（不接受模糊答案）
4. 填空位置应考查关键概念，而非无关紧要的词
5. 题目必须紧扣考点所属学科（仅当考点属于 AI 领域时才要求与 AI 强相关）

输出JSON：
{
  "questions": [{
    "id": "{qid}",
    "type": "fill_blank",
    "difficulty": "primary|junior|senior",
    "subject": "知识点名称",
    "knowledge_points": ["考点"],
    "dimension": "技术实现",
    "difficulty_level": "basic|medium|hard",
    "content": {
      "stem": "小明在训练一个图像分类模型时，首先需要收集大量带有___的图片数据，然后将数据分为___集和___集，前者用于训练，后者用于评估模型效果。",
      "blanks_count": 3
    },
    "answer": {"blanks": ["标签", "训练", "测试"]},
    "explanation": "填空1: 监督学习需要标注数据即标签；填空2/3: 数据集通常划分为训练集和测试集",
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
- 每空只接受一个标准答案，不接受同义词（除非在blanks中列出所有可接受答案）
- 题干要有足够的上下文让学生推断答案
- 不考死记硬背，考理解和应用

请输出以上JSON格式。"""


def generate_fill_blank(knowledge_point: dict, difficulty: str, count: int = 1) -> list[dict]:
    kp_title = knowledge_point.get("title", "未知知识点")
    kp_detail = knowledge_point.get("detail", "")
    grade_level = knowledge_point.get("grade_level", difficulty)

    prompt = f"考点：{kp_title}\n内容：{kp_detail}\n目标学段：{grade_level}\n生成{count}道填空题"

    questions = []
    for i in range(count):
        qid = uuid.uuid4().hex[:8]
        p = FILL_BLANK_PROMPT.replace("{qid}", qid)
        response = chat(
            [{"role": "system", "content": p}, {"role": "user", "content": prompt}],
            temperature=0.8, max_tokens=2000, json_mode=False, model=GENERATION_MODEL,  # DeepSeek V4 Pro
        )
        try:
            result = json.loads(response)
            for q in result.get("questions", []):
                q["id"] = uuid.uuid4().hex[:8]  # 确保唯一ID
                q.setdefault("difficulty", grade_level)
                q.setdefault("quality_score", None)
                q.setdefault("retry_count", 0)
                questions.append(q)
        except json.JSONDecodeError:
            break
    return questions
