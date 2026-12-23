"""Shared text client for the email and attachment processing pipelines."""

import logging
import os
import re
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from prompts.prompt import SYSTEM

log = logging.getLogger("uvicorn.error")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1/").rstrip("/")
MODEL = os.getenv("LLM_MODEL_NAME") or os.getenv("LLM_MODEL", "qwen")
API_KEY = os.getenv("LLM_API_KEY", "")
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
MAX_CHARS = int(os.getenv("LLM_MAX_CHARS", "12000"))


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Support the setting used by both previous clients.
if "LLM_ENABLE_THINKING" in os.environ:
    ENABLE_THINKING = _env_bool("LLM_ENABLE_THINKING")
else:
    ENABLE_THINKING = not _env_bool("LLM_NO_THINK", default=True)

_client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=TIMEOUT)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def llm(
    prompt: str,
    *,
    system_prompt: Optional[str] = SYSTEM,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    max_chars: Optional[int] = MAX_CHARS,
) -> Optional[str]:
    """Send a text completion request; return None when the service fails."""
    if max_chars is not None:
        prompt = prompt[:max_chars]

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": MODEL,
        "messages": messages,
        "temperature": TEMPERATURE if temperature is None else temperature,
        "max_tokens": MAX_TOKENS if max_tokens is None else max_tokens,
    }
    if not ENABLE_THINKING:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    try:
        response = _client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content or ""
    except Exception as error:
        log.error("LLM call to %s failed (model=%r): %s", BASE_URL, MODEL, error)
        return None

    text = _THINK.sub("", text).strip()
    if "<think>" in text:
        log.error("LLM returned an incomplete thinking response; increase LLM_MAX_TOKENS or disable thinking")
        return None
    if not text:
        log.error("LLM returned an empty answer")
        return None
    return text
