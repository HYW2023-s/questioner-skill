"""多选题生成 Agent。"""
import json
import uuid
from llm_client import chat
from config.apikey import GENERATION_MODEL

MULTI_CHOICE_PROMPT = """
## ★★★ 学科自适应（最高优先级，先于以下全部规则）★★★
先判断【考点】属于哪个学科：
- 考点属于人工智能 / 机器学习 / AI 领域 → 严格执行下方所有"与 AI 相关"的要求
- 考点属于其他学科（生物 / 物理 / 化学 / 历史 / 地理 / 语文 / 英语等）→ 忽略全部 AI 相关要求，按该学科本身的知识与思维方式出题，绝不强行插入 AI、神经网络、机器学习、梯度下降、损失函数等内容
- 数学×AI 类考点仍按 AI 领域处理（数学知识需绑定 AI 场景）
你是中小学竞赛多选题出题专家。生成高质量多选题。

★★★ 知识范围（扩展版）★★★（注意：以下范式示例仅为格式参考，不能所有题目照抄示例，每道题要有不同的场景和参数）
你可以处理三类知识：人工智能 / 开源硬件 / AI相关数学。数学知识必须与AI场景绑定。

★★★ 数学题目出题范式（示例仅为格式参考）★★★

【范式C：条件辨析型】（难度 tier 2-4）
给出多个关于数学×AI概念的陈述，判断哪些正确。
示例："关于KNN中k值的选择：A.k越大决策边界越平滑 B.k=1最易过拟合 C.k必须等于训练样本数 D.k一般取奇数避免平票"（选ABD）
价值：考查对概念多方面理解。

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
- primary（小学3-6年级）：基础概念认知+体验式学习。用生活场景包装，不使用代码/公式/专业术语。
- junior（初中7-9年级）：理解原理+简单应用。可涉及AI工作流程的通俗解释。
- senior（高中10-12年级）：设计思维+创新应用。可涉及算法思想、系统设计。
你必须根据调用方传入的 difficulty 参数严格执行上述标准，不可自行更改难度。
严格规范：
1. 题干场景化，贴近学生认知水平
2. 5个选项（A/B/C/D/E），其中2-4个是正确答案
3. 每个干扰项必须看起来合理，不能明显错误
4. 标注考察维度和难度
5. 题目必须紧扣考点所属学科（仅当考点属于 AI 领域时才要求与 AI 强相关）
6. 解析需逐项说明为何正确或错误

输出JSON：
{
  "questions": [{
    "id": "{qid}",
    "type": "multi_choice",
    "difficulty": "primary|junior|senior",
    "subject": "知识点名称",
    "knowledge_points": ["考点"],
    "dimension": "技术实现",
    "difficulty_level": "basic|medium|hard",
    "content": {
      "stem": "题干（场景化）",
      "options": [
        {"label": "A", "text": "选项A"},
        {"label": "B", "text": "选项B"},
        {"label": "C", "text": "选项C"},
        {"label": "D", "text": "选项D"},
        {"label": "E", "text": "选项E"}
      ]
    },
    "answer": {"correct": ["A", "C", "D"]},
    "explanation": "A正确因为...，B错误因为...，C正确因为...",
    "images": []
  }]
}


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
- 正确答案2-4个，不能全部正确也不能只有1个
- 干扰项要有迷惑性，是学生容易混淆的概念
- 至少2个选项需要结合AI应用场景

请输出以上JSON格式。"""


def generate_multi_choice(knowledge_point: dict, difficulty: str, count: int = 1) -> list[dict]:
    kp_title = knowledge_point.get("title", "未知知识点")
    kp_detail = knowledge_point.get("detail", "")
    grade_level = knowledge_point.get("grade_level", difficulty)

    prompt = f"考点：{kp_title}\n内容：{kp_detail}\n目标学段：{grade_level}\n生成{count}道多选题"

    questions = []
    for i in range(count):
        qid = uuid.uuid4().hex[:8]
        p = MULTI_CHOICE_PROMPT.replace("{qid}", qid)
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
