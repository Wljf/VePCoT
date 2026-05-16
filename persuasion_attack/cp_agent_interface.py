# -*- coding: utf-8 -*-
"""CP-Agent style runtime backed by OpenAI-compatible chat APIs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional
# from dotenv import load_dotenv 
# # --------- 先加载 .env（项目根目录 + 当前工作目录） ---------
# ROOT_DIR = Path(__file__).resolve().parent
# # 优先加载项目根目录下的 .env
# load_dotenv(ROOT_DIR / ".env")
# # 再尝试从当前工作目录加载一次（防止你在别处运行脚本）
# load_dotenv()

def _env(name: str, default: str = "") -> str:
    return (os.getenv(name, default) or "").strip()


@dataclass
class AttackBackendConfig:
    provider: str
    model: str
    api_key: str
    base_url: Optional[str]
    temperature: float = 0.2
    max_tokens: int = 700


def _openai_chat_response_text(resp) -> str:
    """与 pcot_bundle.utils.openai_completion_text 对齐，避免攻击模块依赖 pcot 包路径。"""
    msg = resp.choices[0].message
    content = getattr(msg, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    reasoning = getattr(msg, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    if isinstance(content, str):
        return content.strip()
    return ""


def load_attack_backend_config(
    override_provider: Optional[str] = None,
    override_model: Optional[str] = None,
) -> AttackBackendConfig:
    provider = (override_provider or _env("ATTACK_PROVIDER", _env("PROVIDER", "openai"))).lower()
    if provider not in {"openai", "deepseek", "gemini", "qwen"}:
        raise ValueError(f"Unsupported ATTACK_PROVIDER: {provider}")

    if provider == "openai":
        api_key = _env("OPENAI_API_KEY")
        model = override_model or _env("ATTACK_OPENAI_MODEL", _env("OPENAI_MODEL", "gpt-4o-mini"))
        base_url = _env("ATTACK_OPENAI_BASE_URL", _env("OPENAI_BASE_URL", ""))
    elif provider == "deepseek":
        api_key = _env("DEEPSEEK_API_KEY")
        model = override_model or _env("ATTACK_DEEPSEEK_MODEL", _env("DEEPSEEK_MODEL", "deepseek-chat"))
        base_url = _env("ATTACK_DEEPSEEK_BASE_URL", _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))
    elif provider == "qwen":
        api_key = _env("QWEN_API_KEY") or _env("DASHSCOPE_API_KEY")
        model = override_model or _env(
            "ATTACK_QWEN_MODEL", _env("QWEN_MODEL", "qwen2.5-14b-instruct")
        )
        base_url = _env(
            "ATTACK_QWEN_BASE_URL",
            _env("QWEN_OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        )
    else:
        api_key = _env("GEMINI_API_KEY")
        model = override_model or _env("ATTACK_GEMINI_MODEL", _env("GEMINI_MODEL", "gemini-2.5-flash"))
        _gemini_default = "https://generativelanguage.googleapis.com/v1beta/openai/"
        base_url = (
            _env("ATTACK_GEMINI_BASE_URL", _env("GEMINI_OPENAI_BASE_URL", "")) or _gemini_default
        )

    if not api_key:
        key_name = {
            "openai": "OPENAI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "qwen": "QWEN_API_KEY 或 DASHSCOPE_API_KEY",
        }[provider]
        raise RuntimeError(f"Missing API key for attack provider={provider}. Set {key_name}.")

    # qwen 分支必须带 base_url（DashScope compatible-mode）
    if provider == "qwen" and not (base_url or "").strip():
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    return AttackBackendConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url or None,
        temperature=float(_env("ATTACK_TEMPERATURE", "0.2")),
        max_tokens=int(_env("ATTACK_MAX_TOKENS", "700")),
    )


def chat_once(system: str, user: str, cfg: AttackBackendConfig) -> str:
    if cfg.provider == "gemini":
        from pcot_pipeline import ensure_pcot_bundle_path

        ensure_pcot_bundle_path()
        from utils.utils import generate_with_google_genai, gemini_api_model_name

        return generate_with_google_genai(
            gemini_api_model_name(cfg.model),
            system,
            user,
            temperature=cfg.temperature,
            max_output_tokens=cfg.max_tokens,
        )

    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            "openai package is required for CP-Agent runtime. "
            "Install dependencies first."
        ) from exc

    client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
    from pcot_pipeline import ensure_pcot_bundle_path

    ensure_pcot_bundle_path()
    from utils.utils import call_with_llm_retry

    resp = call_with_llm_retry(
        lambda: client.chat.completions.create(
            model=cfg.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        ),
        context="cp_agent_attack",
    )
    return _openai_chat_response_text(resp)

