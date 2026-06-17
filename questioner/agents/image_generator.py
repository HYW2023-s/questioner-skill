"""图片生成 Agent：通过 WaveSpeed GPT Image 2 为题目生成配图。"""
import os
import uuid
import urllib.request
import ssl
from pathlib import Path

ssl._create_unverified_context()

from config.settings import WAVESPEED_API_KEY

import wavespeed

IMAGES_DIR = Path(__file__).parent.parent / "data" / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
#  模板体系：根据题目类型选择不同的 prompt 模板
#  核心原则：配图是题干的插图，绝不能包含答案、正确选项、计算结果
# ============================================================

TEMPLATE_SCENE = """A warm, child-friendly educational illustration for a Chinese elementary school AI textbook (age 8-12).
Scene: {scene}
Style: cartoon style, soft warm colors (orange, light blue, cream), clean white background, 16:9 landscape format.
Text in image: ONLY simple Chinese labels like "{labels}". NO answers, NO options (A/B/C/D), NO formulas.
CRITICAL: The image is an ILLUSTRATION for the question only. It must NOT show which answer is correct, which option to choose, or what the solution is. If the question is "which method should he choose", do NOT draw the correct method being used — draw the problem situation before any choice is made.
The image should look like it belongs in a printed textbook — simple, clear, inviting."""

TEMPLATE_COMPARISON = """A side-by-side comparison illustration for a Chinese elementary school AI textbook.
Left side: {left}. Right side: {right}.
Style: flat vector educational illustration, soft pastel colors, 16:9 landscape, white background.
Labels in Chinese only. NO "correct/incorrect" markings, NO checkmarks or X marks, NO answers.
The two sides should look visually distinct but equally appealing."""

TEMPLATE_MATCHING = """A clean matching exercise worksheet layout for Chinese elementary students.
Left column: {left_items} — show these as simple icons with circled numbers ①②③④⑤.
Right column: {right_items} — show these as text labels A B C D E.
Style: black outlines on white background, textbook worksheet style, 16:9.
CRITICAL: The items in the right column MUST be displayed in a DIFFERENT order than the correct answers. Students are supposed to draw lines to match them — do NOT pre-draw any connecting lines. Do NOT show which pairs are correct."""

TEMPLATE_PROCESS = """A step-by-step generic educational diagram for a Chinese elementary school AI textbook.
Process: {process}
Style: flowchart style with rounded boxes, blue (#4A90D9) and orange (#F5A623) accents, 16:9 landscape, clean white background.
Labels in Chinese — use GENERIC terms only (e.g. "输入数据" not "小明看动画片", "处理" not "推荐动画片", "输出结果" not "推荐相似内容"). Do NOT reveal the specific answer to the question. The image shows the abstract process, not the concrete solution."""


def _pick_template(question: dict) -> tuple[str, dict] | None:
    """根据题目内容选择模板并构建参数。返回 (模板名, 参数字典) 或 None。"""
    stem = question.get("content", {}).get("stem", question.get("subject", ""))
    qtype = question.get("type", "")
    subject = question.get("subject", "")

    lower = (stem + subject).lower()

    # 需要对比的
    compare_keywords = ["对比", "比较", "区别", "不同", "vs", "人和机器", "人类和ai", "人和ai"]
    if any(k in lower for k in compare_keywords):
        left = "人类" if "人" in lower else "AI方式"
        right = "AI方式" if left == "人类" else "人类方式"
        if "机器人" in lower:
            left, right = "人类司机", "自动驾驶"
        if "翻译" in lower:
            left, right = "人工翻译", "机器翻译"
        return ("comparison", {"left": left, "right": right})

    # 流程/步骤
    if qtype == "simulation" or any(k in lower for k in ["步骤", "流程", "过程", "计算"]):
        return ("process", {"process": stem[:300]})

    # 场景类（默认）
    scene_map = {
        "音箱": "一个中国小男孩对着桌上的智能音箱说话，音箱发出柔和的光",
        "语音": "一个中国小男孩对着桌上的智能音箱说话，音箱发出柔和的光",
        "扫地": "一台圆形的扫地机器人在客厅地板上清扫，旁边有沙发和茶几",
        "机器人": "一台可爱的机器人在校园里和学生互动",
        "手机": "一个中国小学生用手机拍照识别一朵花或一只小动物",
        "拍照": "一个中国小学生用手机拍照识别一朵花或一只小动物",
        "识别": "一个中国小学生用手机拍照识别一朵花或一只小动物",
        "红绿灯": "一个十字路口有红绿灯，一辆卡通小车停在路口",
        "交通": "一个十字路口有红绿灯，一辆卡通小车停在路口",
        "垃圾": "一个中国小学生站在分类垃圾桶前，手里拿着一个塑料瓶",
        "分类": "一个中国小学生站在分类垃圾桶前，手里拿着一个塑料瓶",
        "翻译": "一个中国小学生对着手机说话，手机屏幕显示翻译结果",
        "人脸": "一个中国小学生在学校门口看着人脸识别门禁屏幕",
        "画画": "一个中国小学生坐在画板前，旁边有一台显示AI绘画界面的电脑",
        "音乐": "一个中国小学生戴着耳机，面前有一台显示音符的电脑屏幕",
        "游戏": "一个中国小学生坐在电脑前，屏幕上显示简单的AI游戏画面",
        "下棋": "一个中国小学生和一个机器人对坐下棋",
    }
    scene = None
    for kw, s in scene_map.items():
        if kw in lower:
            scene = s
            break
    if not scene:
        scene = "一个中国小学生在教室里操作电脑学习AI知识"

    labels = "AI" if "AI" in lower or "人工智能" in lower else ""
    return ("scene", {"scene": scene, "labels": labels})


def generate_image(description: str, model: str = "openai/gpt-image-2/text-to-image",
                   aspect_ratio: str = "16:9", timeout: float = 180.0) -> dict | None:
    """用 GPT Image 2 生成配图，下载到本地，返回 {url, local_path}。"""
    try:
        input_params = {"prompt": description[:1500]}
        if aspect_ratio:
            input_params["aspect_ratio"] = aspect_ratio

        output = wavespeed.run(model, input_params, timeout=timeout)
        url = output["outputs"][0]

        filename = f"{uuid.uuid4().hex[:8]}.jpeg"
        local_path = str(IMAGES_DIR / filename)

        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            with open(local_path, "wb") as f:
                f.write(resp.read())

        return {"url": url, "local_path": local_path}
    except Exception as e:
        print(f"  ⚠️ 图片生成/下载失败: {e}")
        return None


def should_generate_image(question: dict) -> bool:
    """LLM 判断题目是否需要配图。"""
    from llm_client import chat

    qtype = question.get("type", "")
    content = question.get("content", {})
    stem = content.get("stem", question.get("subject", ""))
    subject = question.get("subject", "")

    if qtype == "matching":
        return False  # 连线题放弃生图

    prompt = f"""你是中小学AI教育配图专家。判断这道题是否需要配一张示意图。

题目类型：{qtype}
题目主题：{subject}
题目内容：{stem[:300]}

配图原则：
- 题目涉及具体场景/物体/流程，学生看图更有代入感 → YES
- 题目是纯概念定义/文字判断/无视觉元素 → NO
- 判断题、纯文本填空题一般不需要图 → NO
- 仿真题需要参考图 → YES
- 不要滥配，只在确实有帮助时才配图

请只回答 YES 或 NO。"""

    try:
        response = chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=10)
        return "YES" in response.upper()
    except:
        return False


def generate_image_for_question(question: dict) -> dict | None:
    """为一整道题生成配图。自动选择模板，构建 prompt，调用生成 API。"""
    tpl = _pick_template(question)
    if not tpl:
        return None

    template_name, params = tpl
    if template_name == "scene":
        prompt = TEMPLATE_SCENE.format(**params)
    elif template_name == "comparison":
        prompt = TEMPLATE_COMPARISON.format(**params)
    elif template_name == "process":
        prompt = TEMPLATE_PROCESS.format(**params)
    else:
        return None

    return generate_image(prompt)


