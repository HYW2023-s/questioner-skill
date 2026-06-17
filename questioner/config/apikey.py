"""API Key 统一配置入口。

配置优先级（从高到低）：
    1. 环境变量（export DEEPSEEK_API_KEY=sk-xxx）
    2. Skill 配置文件（~/.claude/questioner/config.json）
    3. 无默认值 — 必须由用户提供

使用方式：
    from config.apikey import DEEPSEEK_API_KEY, BAILIAN_API_KEY

Skill 配置文件格式见 questioner-skill/scripts/config_template.json
"""
import json
import os
from pathlib import Path


def _load_skill_config() -> dict:
    """从 Skill 配置文件加载配置。"""
    config_paths = [
        Path.home() / ".claude" / "questioner" / "config.json",
    ]
    for config_path in config_paths:
        if config_path.exists():
            try:
                with open(config_path) as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
    return {}


def _env_or(key: str, fallback: str = "") -> str:
    """环境变量 > Skill 配置文件 > fallback."""
    # 环境变量优先
    env_val = os.environ.get(key)
    if env_val:
        return env_val
    # 其次 Skill 配置文件
    skill_cfg = _load_skill_config()
    # 映射环境变量名到配置文件的 key
    config_key_map = {
        "DEEPSEEK_API_KEY": "deepseek_api_key",
        "DASHSCOPE_API_KEY": "bailian_api_key",
        "MYSQL_HOST": "mysql_host",
        "MYSQL_PORT": "mysql_port",
        "MYSQL_USER": "mysql_user",
        "MYSQL_PASSWORD": "mysql_password",
        "MYSQL_DATABASE": "mysql_database",
    }
    config_key = config_key_map.get(key, key.lower())
    config_val = skill_cfg.get(config_key, "")
    if config_val:
        return str(config_val)
    return fallback


# === DeepSeek ===
DEEPSEEK_API_KEY = _env_or("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

# === 阿里云百炼 (DashScope) ===
DASHSCOPE_API_KEY = _env_or("DASHSCOPE_API_KEY")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
BAILIAN_API_KEY = DASHSCOPE_API_KEY  # 复用
BAILIAN_BASE_URL = DASHSCOPE_BASE_URL

# === 火山引擎 LAS ===
LAS_API_KEY = _env_or("LAS_API_KEY")
LAS_BASE_URL = "https://operator.las.cn-beijing.volces.com/api/v1"

# === 火山方舟 ARK ===
ARK_API_KEY = _env_or("ARK_API_KEY")
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
ARK_ENDPOINT_ID = _env_or("ARK_ENDPOINT_ID")

# === WaveSpeed (图片生成) ===
WAVESPEED_API_KEY = _env_or("WAVESPEED_API_KEY", "")

# === MySQL ===
MYSQL_HOST = _env_or("MYSQL_HOST", "localhost")
MYSQL_PORT = int(_env_or("MYSQL_PORT", "3306"))
MYSQL_USER = _env_or("MYSQL_USER", "root")
MYSQL_PASSWORD = _env_or("MYSQL_PASSWORD", "")
MYSQL_DATABASE = _env_or("MYSQL_DATABASE", "questioner")

# === 模型 ===
GENERATION_MODEL = "deepseek-v4-pro"
EVALUATION_MODEL = "deepseek-chat"
BAILIAN_MODEL = "qwen-max"
DEEPSEEK_MODEL = "deepseek-v4-pro"
MAX_RETRY_COUNT = 1

# === 路径 ===
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BATCHES_DIR = DATA_DIR / "batches"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
LEARNING_DIR = PROJECT_ROOT / "题目团队小组长学习内容"
KNOWLEDGE_BASE_PATH = DATA_DIR / "question_leader_knowledge_base.md"
