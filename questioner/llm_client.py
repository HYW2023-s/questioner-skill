"""统一的 LLM 调用客户端，支持 DeepSeek 和火山方舟。内置指数退避重试。"""
import json
import time
import urllib.request
import urllib.error
from config.settings import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    ARK_API_KEY, ARK_BASE_URL, ARK_ENDPOINT_ID,
    BAILIAN_API_KEY, BAILIAN_BASE_URL, BAILIAN_MODEL,
)
from logger import get_logger

log = get_logger("llm_client")

MAX_RETRIES = 5
BASE_DELAY = 2


class BalanceError(RuntimeError):
    """API 余额不足异常，需要用户充值后继续。"""
    pass


def _api_call(url: str, api_key: str, body: dict, timeout: int = 120) -> dict:
    """带指数退避重试的 API 调用。所有 API 请求的统一入口。"""
    data = json.dumps(body).encode()
    last_error = None
    model = body.get("model", "unknown")
    t0 = time.time()

    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(url, data=data, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        })
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            elapsed = time.time() - t0
            result = json.loads(resp.read())
            # 记录成功
            usage = result.get("usage", {})
            log.info(
                "API 调用成功",
                model=model,
                elapsed=round(elapsed, 2),
                retry=attempt,
                tokens_in=usage.get("prompt_tokens", 0),
                tokens_out=usage.get("completion_tokens", 0),
            )
            return result
        except urllib.error.HTTPError as e:
            error_body = e.read().decode()
            # 余额不足检测（HTTP 402 或错误信息含余额关键字）
            if e.code == 402 or any(kw in error_body.lower() for kw in [
                "balance", "insufficient", "余额", "quota", "billing",
                "not enough", "account", "充值", "欠费",
            ]):
                log.error("API 余额不足", model=model, status_code=e.code, error_body=error_body[:300])
                raise BalanceError(f"API 余额不足，请充值后继续。详情: {error_body[:300]}")
            if e.code in (429, 503):
                delay = BASE_DELAY ** (attempt + 1)
                log.warning(
                    f"API {e.code} 繁忙，重试中",
                    model=model,
                    status_code=e.code,
                    attempt=attempt + 1,
                    wait_s=delay,
                )
                time.sleep(delay)
                last_error = RuntimeError(f"API error {e.code}: {error_body[:200]}")
                continue
            log.error(
                f"API 调用失败 HTTP {e.code}",
                model=model,
                status_code=e.code,
                error_body=error_body[:300],
                elapsed=round(time.time() - t0, 2),
            )
            raise RuntimeError(f"API error {e.code}: {error_body[:500]}")
        except (ConnectionResetError, TimeoutError, OSError) as e:
            delay = BASE_DELAY ** (attempt + 1)
            log.warning(
                f"网络错误 {type(e).__name__}，重试中",
                model=model,
                error_type=type(e).__name__,
                attempt=attempt + 1,
                wait_s=delay,
            )
            time.sleep(delay)
            last_error = e
            continue

    elapsed = time.time() - t0
    log.error(
        f"API 最终失败，已重试 {MAX_RETRIES} 次",
        model=model,
        retries=MAX_RETRIES,
        elapsed=round(elapsed, 2),
    )
    raise RuntimeError(f"API 调用失败，已重试 {MAX_RETRIES} 次: {last_error}")


def _build_deepseek_request(messages: list[dict], temperature: float = 0.7,
                            max_tokens: int = 4096, response_format: dict | None = None):
    body = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        body["response_format"] = response_format
    return body


def _build_ark_request(messages: list[dict], temperature: float = 0.7,
                       max_tokens: int = 4096):
    return {
        "model": ARK_ENDPOINT_ID,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def chat(messages: list[dict], temperature: float = 0.7,
         max_tokens: int = 4096, json_mode: bool = False,
         model: str | None = None, timeout: int = 180) -> str:
    """调用 LLM 文本模型（支持 DeepSeek / 阿里云百炼），返回 response 文本。

    Args:
        model: None=默认BAILIAN_MODEL(qwen-max)。指定则覆盖。
        json_mode: True时百炼用response_format json_object，DeepSeek用正则提取。
    """
    actual_model = model or BAILIAN_MODEL
    is_bailian = "qwen" in actual_model

    body = _build_deepseek_request(messages, temperature, max_tokens)
    body["model"] = actual_model
    body["messages"] = list(messages)

    if is_bailian:
        api_url = f"{BAILIAN_BASE_URL}/chat/completions"
        api_key = BAILIAN_API_KEY
        # 百炼：真正的 response_format json_object
        if json_mode:
            body["response_format"] = {"type": "json_object"}
    else:
        api_url = f"{DEEPSEEK_BASE_URL}/chat/completions"
        api_key = DEEPSEEK_API_KEY

    for attempt in range(5):
        result = _api_call(api_url, api_key, body, timeout=timeout)
        choice = result["choices"][0]
        content = choice["message"]["content"]

        if not content or not content.strip():
            # ★ 推理模型（deepseek-v4-pro）的 reasoning token 计入 max_tokens：
            # finish_reason=length 且 content 为空 = 推理吃光了额度。
            # 空重试同样的请求大概率再次失败，必须加大 max_tokens。
            finish = choice.get("finish_reason", "")
            reasoning_len = len(choice["message"].get("reasoning_content") or "")
            if finish == "length" or reasoning_len > 0:
                body["max_tokens"] = min(body.get("max_tokens", 4096) * 2, 16384)
                log.warning(
                    f"content为空(推理耗尽max_tokens)，加倍重试 {attempt+1}/5",
                    finish_reason=finish, new_max_tokens=body["max_tokens"],
                )
            else:
                log.warning(f"API 返回空串，重试 {attempt+1}/5", attempt=attempt + 1)
            continue

        # 百炼 json_object 直接返回 JSON 字符串（仅适合两层以内嵌套）
        if json_mode and is_bailian:
            return content

        # 其余情况：从自由输出中提取 JSON（对象或数组），提不到则原样返回
        extracted = _extract_json(content)
        return extracted if extracted else content

    return ""


def _extract_json(content: str) -> str | None:
    """从 LLM 自由输出中提取 JSON。支持对象 {...} 和数组 [...]，
    自动去掉 markdown 代码块包裹和 JSON 前后的多余文字。"""
    import re

    cleaned = re.sub(r'^```(?:json)?\s*\n?', '', content.strip())
    cleaned = re.sub(r'\n?```\s*$', '', cleaned)

    # 找到第一个 { 或 [，从那里开始做括号配对扫描（忽略字符串内部的括号）
    start = None
    for i, ch in enumerate(cleaned):
        if ch in '{[':
            start = i
            break
    if start is None:
        return None

    open_ch = cleaned[start]
    close_ch = '}' if open_ch == '{' else ']'
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in '{[':
            depth += 1
        elif ch in '}]':
            depth -= 1
            if depth == 0:
                return cleaned[start:i + 1]

    # 括号未闭合（输出被截断）：退回贪婪匹配，交给调用方报错
    m = re.search(r'[\{\[][\s\S]*[\}\]]', cleaned)
    return m.group() if m else None


def chat_with_vision(messages: list[dict], temperature: float = 0.7,
                     max_tokens: int = 4096) -> str:
    """调用火山方舟 Vision 模型，支持图片输入。"""
    body = _build_ark_request(messages, temperature, max_tokens)
    result = _api_call(f"{ARK_BASE_URL}/chat/completions", ARK_API_KEY, body)
    return result["choices"][0]["message"]["content"]
