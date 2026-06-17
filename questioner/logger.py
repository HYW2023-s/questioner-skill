"""统一日志系统：支持文件轮转、结构化上下文、错误追踪。

使用方式：
    from logger import get_logger
    log = get_logger(__name__)

    # 普通日志
    log.info("开始生成题目", extra={"batch_id": batch_id, "qtype": "single_choice"})

    # 带上下文的日志（自动注入 agent/batch/question 信息）
    log = log.bind(agent="team_leader", batch_id="abc123")
    log.info("分析需求完成")  # 自动携带 agent + batch_id

    # 异常日志（自动记录 traceback）
    try:
        ...
    except Exception:
        log.exception("API 调用失败")

日志文件：
    logs/questioner.log      — 全部日志（按天轮转，保留 30 天）
    logs/errors.log          — 仅 ERROR 及以上（按天轮转，保留 90 天）

查询示例：
    grep "batch_id.*abc123" logs/questioner.log     # 按批次查询
    grep "agent.*quality" logs/errors.log            # 按 agent 查错误
    cat logs/questioner.log | python3 -m json.tool  # 结构化解析
"""

import logging
import logging.handlers
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from functools import wraps
from contextvars import ContextVar

LOGS_DIR = Path(__file__).parent / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ContextVar 用于跨模块传递上下文（agent/batch/question 信息）
_ctx_agent: ContextVar[str | None] = ContextVar("agent", default=None)
_ctx_batch_id: ContextVar[str | None] = ContextVar("batch_id", default=None)
_ctx_question_id: ContextVar[str | None] = ContextVar("question_id", default=None)


class StructuredFormatter(logging.Formatter):
    """结构化 JSON 日志格式化器，方便 grep 和 jq 解析。"""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        base = {
            "ts": ts,
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # 注入上下文
        agent = _ctx_agent.get()
        if agent:
            base["agent"] = agent
        bid = _ctx_batch_id.get()
        if bid:
            base["batch_id"] = bid
        qid = _ctx_question_id.get()
        if qid:
            base["question_id"] = qid

        # 注入 extra 字段（所有通过 extra= 或 log.info(msg, key=val) 传入的字段）
        for key in ("agent", "batch_id", "question_id", "qtype", "difficulty",
                     "elapsed", "retry", "status", "error_type",
                     "model", "tokens_in", "tokens_out"):
            val = getattr(record, key, None)
            if val is not None:
                base[key] = val

        # 异常信息
        if record.exc_info and record.exc_info[1]:
            base["error"] = str(record.exc_info[1])
            base["traceback"] = traceback.format_exception(*record.exc_info)

        return json.dumps(base, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """开发环境控制台格式：带颜色标记。"""

    COLORS = {
        "DEBUG": "\033[36m",     # cyan
        "INFO": "\033[0m",       # default
        "WARNING": "\033[33m",   # yellow
        "ERROR": "\033[31m",     # red
        "CRITICAL": "\033[35m",  # magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        parts = [f"{color}[{record.levelname[0]}]{self.RESET} "]

        agent = _ctx_agent.get()
        if agent:
            parts.append(f"\033[90m[{agent}]\033[0m ")
        bid = _ctx_batch_id.get()
        if bid:
            parts.append(f"\033[90m[{bid[:8]}]\033[0m ")

        parts.append(record.getMessage())

        if record.exc_info and record.exc_info[1]:
            parts.append(f"\n{color}{record.exc_info[1]}{self.RESET}")

        return "".join(parts)


def setup_logging(level: str = "INFO") -> None:
    """初始化日志系统（幂等：多次调用不会重复添加 handler）。"""
    root = logging.getLogger("questioner")
    if root.handlers:
        return

    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 全量日志文件（JSON 格式，按天轮转）
    full_handler = logging.handlers.TimedRotatingFileHandler(
        filename=str(LOGS_DIR / "questioner.log"),
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8",
    )
    full_handler.setLevel(logging.DEBUG)
    full_handler.setFormatter(StructuredFormatter())
    root.addHandler(full_handler)

    # 错误日志单独文件
    err_handler = logging.handlers.TimedRotatingFileHandler(
        filename=str(LOGS_DIR / "errors.log"),
        when="midnight",
        interval=1,
        backupCount=90,
        encoding="utf-8",
    )
    err_handler.setLevel(logging.ERROR)
    err_handler.setFormatter(StructuredFormatter())
    root.addHandler(err_handler)

    # 控制台输出（人类可读）
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO)
    console.setFormatter(ConsoleFormatter())
    root.addHandler(console)


def get_logger(name: str) -> "BoundLogger":
    """获取日志器。自动去除公共前缀。

    >>> log = get_logger(__name__)  # agents.team_leader → team_leader
    """
    if name.startswith("agents."):
        name = name[len("agents."):]
    elif name.startswith("agents.question_generators."):
        name = name[len("agents.question_generators."):]
    setup_logging()
    return BoundLogger(name)


class BoundLogger:
    """支持上下文绑定的日志器。

    核心方法：
        .bind(agent=..., batch_id=...)  → 返回新 BoundLogger，自动携带上下文
        .info(msg, extra={...})          → 记录日志，可追加一次性 extra
        .exception(msg)                  → 记录异常（自动 traceback）
    """

    def __init__(self, name: str, _bound_extra: dict | None = None):
        self._logger = logging.getLogger(f"questioner.{name}")
        self._bound_extra = _bound_extra or {}

    def bind(self, **kwargs) -> "BoundLogger":
        """绑定上下文，返回新 BoundLogger。不会修改原 logger。"""
        merged = {**self._bound_extra, **kwargs}
        return BoundLogger(self._logger.name.rsplit(".", 1)[-1], _bound_extra=merged)

    def _log(self, level: int, msg: str, extra: dict | None = None, exc_info=None):
        merged = {**self._bound_extra, **(extra or {})}
        # 设置 context vars
        if "agent" in merged:
            _ctx_agent.set(merged["agent"])
        if "batch_id" in merged:
            _ctx_batch_id.set(merged["batch_id"])
        if "question_id" in merged:
            _ctx_question_id.set(merged["question_id"])
        self._logger.log(level, msg, extra=merged, exc_info=exc_info)

    def debug(self, msg: str, **extra):
        self._log(logging.DEBUG, msg, extra)

    def info(self, msg: str, **extra):
        self._log(logging.INFO, msg, extra)

    def warning(self, msg: str, **extra):
        self._log(logging.WARNING, msg, extra)

    def error(self, msg: str, **extra):
        self._log(logging.ERROR, msg, extra)

    def exception(self, msg: str, **extra):
        """记录异常，自动附带 traceback。"""
        self._log(logging.ERROR, msg, extra, exc_info=True)


def log_call(agent: str = None):
    """装饰器：自动记录函数调用、耗时、异常。

    @log_call(agent="quality_reviewer")
    def quality_reviewer_node(state):
        ...
    """
    def deco(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            log = get_logger(func.__module__).bind(agent=agent or func.__name__)
            log.debug(f"→ {func.__name__} 开始")
            t0 = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - t0
                log.debug(f"← {func.__name__} 完成", elapsed=round(elapsed, 2))
                return result
            except Exception as e:
                elapsed = time.time() - t0
                log.exception(f"✗ {func.__name__} 失败", elapsed=round(elapsed, 2))
                raise
        return wrapper
    return deco


# 快速查询辅助函数
def query_logs(pattern: str = None, level: str = None, agent: str = None,
               batch_id: str = None, tail: int = 100) -> list[dict]:
    """查询日志文件（按天轮转下只查当前文件）。

    >>> query_logs(agent="team_leader", level="ERROR")
    >>> query_logs(batch_id="abc123")
    """
    log_file = LOGS_DIR / "questioner.log"
    if not log_file.exists():
        return []

    results = []
    with open(log_file, encoding="utf-8") as f:
        lines = f.readlines()
        for line in lines[-tail:]:
            try:
                record = json.loads(line.strip())
                if pattern and pattern not in json.dumps(record, ensure_ascii=False):
                    continue
                if level and record.get("level") != level.upper():
                    continue
                if agent and record.get("agent") != agent:
                    continue
                if batch_id and record.get("batch_id") != batch_id:
                    continue
                results.append(record)
            except json.JSONDecodeError:
                continue
    return results


def tail_errors(n: int = 20) -> list[dict]:
    """快速查看最近 N 条错误日志。"""
    err_file = LOGS_DIR / "errors.log"
    if not err_file.exists():
        return []
    results = []
    with open(err_file, encoding="utf-8") as f:
        for line in f.readlines()[-n:]:
            try:
                results.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return results
