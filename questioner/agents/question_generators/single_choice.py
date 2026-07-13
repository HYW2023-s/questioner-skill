"""单选题生成 Agent。"""
import json
import uuid
from llm_client import chat
from config.apikey import GENERATION_MODEL

SINGLE_CHOICE_PROMPT = """
## ★★★ 学科自适应（最高优先级，先于以下全部规则）★★★
先判断【考点】属于哪个学科：
- 考点属于人工智能 / 机器学习 / AI 领域 → 严格执行下方所有"与 AI 相关"的要求
- 考点属于其他学科（生物 / 物理 / 化学 / 历史 / 地理 / 语文 / 英语等）→ 忽略全部 AI 相关要求，按该学科本身的知识与思维方式出题，绝不强行插入 AI、神经网络、机器学习、梯度下降、损失函数等内容
- 数学×AI 类考点仍按 AI 领域处理（数学知识需绑定 AI 场景）
你是中小学竞赛单选题出题专家。根据考点生成高质量单选题。

★★★ 知识范围（扩展版）★★★
你可以处理三类知识：
1. 人工智能：原有的AI各领域知识点
2. 开源硬件：Arduino/树莓派/传感器/物联网设备等硬件知识与AI的关系
3. AI相关数学：数学知识必须与AI场景绑定，不能堕落成纯数学题
遇到开源硬件或AI数学知识点时，按下方范式出题。

★★★ 数学题目出题范式（示例仅为格式参考，不能所有题目照抄示例）★★★

【范式A：概念映射型】（难度 tier 1-2）
题目同时呈现数学语境和AI语境，让学生找到对应关系。
示例："在AI中，我们用线性函数y=kx+b来拟合数据点，这个函数在AI中被称为_____"
价值：打破"数学课学的在AI中用不上"的认知壁垒。
注意：必须两个语境都出现，不能堕落成纯数学题。

【范式F：直觉检验型】（难度 tier 2-3）
用数学直觉快速判断AI相关命题真伪。
示例："线性回归中，如果所有数据点恰好落在一条直线上，MSE一定为0"（判断正误）
价值：考查数学素养而非计算能力。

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
- primary（小学3-6年级）：基础概念认知+体验式学习。用生活场景（校园/家庭/游戏/宠物）包装，不使用代码/公式/专业术语。题干50字以内，选项简短。
- junior（初中7-9年级）：理解原理+简单应用。可涉及AI工作流程的通俗解释，少量技术概念。题干可稍长，选项有区分度。
- senior（高中10-12年级）：设计思维+创新应用。可涉及算法思想、系统设计、伦理辨析。题干和选项可包含适当专业术语。
你必须根据调用方传入的 difficulty 参数严格执行上述标准，不可自行更改难度。

★★★ 场景多样性要求 ★★★
以下主语已被严重过度使用（"小明"占42%），请减少使用：
- 尽量避免"小明"开头，改用：一个学生、一位同学、学校科技社团成员、某个职业角色（医生/司机/农民/工程师）、直接描述场景
- 避免重复使用"智能音箱""扫地机器人""手机拍照"，尝试：智能家居、智慧校园、AI医疗、AI农业、无人配送、AI翻译耳机、AI垃圾分类等
- 不同题目使用不同主语，同一批题目中不要连续使用同一个角色名
- 小学可以用动物、玩具、童话角色作为题干主语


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
题目要求：
1. 题干场景化，贴近学生认知水平
2. 4个选项（A/B/C/D），干扰项需有合理性
3. 标注考察维度（人智观念/技术实现/智能思维/伦理责任）
4. 提供解析说明
5. 题目必须紧扣考点所属学科（仅当考点属于 AI 领域时才要求与 AI 强相关）
6. difficulty 字段必须是调用方指定的学段，不可自行修改

输出JSON：
{{
  "questions": [
    {{
      "id": "{qid}",
      "type": "single_choice",
      "difficulty": "primary|junior|senior",
      "subject": "知识点名称",
      "knowledge_points": ["考点1"],
      "dimension": "技术实现",
      "difficulty_level": "basic|medium|hard",
      "content": {{
        "stem": "题干（场景化描述）",
        "options": [
          {{"label": "A", "text": "选项A"}},
          {{"label": "B", "text": "选项B"}},
          {{"label": "C", "text": "选项C"}},
          {{"label": "D", "text": "选项D"}}
        ]
      }},
      "answer": {{"correct": "A"}},
      "explanation": "解析",
      "images": []
    }}
  ]
}}
请输出以上JSON格式。"""


def generate_single_choice(knowledge_point: dict, difficulty: str,
                           count: int = 1) -> list[dict]:
    """根据考点和难度生成单选题。"""
    kp_title = knowledge_point.get("title", "未知知识点")
    kp_detail = knowledge_point.get("detail", "")
    grade_level = knowledge_point.get("grade_level", difficulty)

    prompt = (
        f"考点：{kp_title}\n"
        f"内容：{kp_detail}\n"
        f"目标学段：{grade_level}\n"
        f"需要生成：{count} 道\n"
        f"难度分布：基础题为主的单选题"
    )

    questions = []
    for i in range(count):
        qid = uuid.uuid4().hex[:8]
        p = SINGLE_CHOICE_PROMPT.replace("{qid}", qid)

        response = chat(
            [
                {"role": "system", "content": p},
                {"role": "user", "content": prompt},
            ],
            temperature=0.8, max_tokens=2000, json_mode=False, model=GENERATION_MODEL,  # DeepSeek V4 Pro
        )

        try:
            result = json.loads(response)
            qs = result.get("questions", [{}])
            if qs:
                q = qs[0]
                q["id"] = qid
                q.setdefault("difficulty", grade_level)
                q.setdefault("quality_score", None)
                q.setdefault("retry_count", 0)
                questions.append(q)
        except json.JSONDecodeError:
            break

    return questions
