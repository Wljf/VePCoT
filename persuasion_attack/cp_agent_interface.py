# -*- coding: utf-8 -*-
"""CP-Agent style runtime backed by OpenAI-compatible chat APIs (DeepSeek / Qwen)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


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
    provider = (override_provider or _env("ATTACK_PROVIDER", "deepseek")).lower()
    if provider not in {"deepseek", "qwen"}:
        raise ValueError(
            f"Unsupported attack provider '{provider}'. Use deepseek or qwen."
        )

    if provider == "deepseek":
        api_key = _env("DEEPSEEK_API_KEY")
        model = override_model or _env("ATTACK_DEEPSEEK_MODEL", _env("DEEPSEEK_MODEL", "deepseek-chat"))
        base_url = _env("ATTACK_DEEPSEEK_BASE_URL", _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))
    else:
        api_key = _env("QWEN_API_KEY") or _env("DASHSCOPE_API_KEY")
        model = override_model or _env("ATTACK_QWEN_MODEL", _env("QWEN_MODEL", "qwen2.5-14b-instruct"))
        base_url = _env(
            "ATTACK_QWEN_BASE_URL",
            _env("QWEN_OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        )

    if not api_key:
        key_name = "DEEPSEEK_API_KEY" if provider == "deepseek" else "QWEN_API_KEY 或 DASHSCOPE_API_KEY"
        raise RuntimeError(f"Missing API key for attack provider={provider}. Set {key_name}.")

    return AttackBackendConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url or None,
        temperature=float(_env("ATTACK_TEMPERATURE", "0.2")),
        max_tokens=int(_env("ATTACK_MAX_TOKENS", "700")),
    )


def chat_once(system: str, user: str, cfg: AttackBackendConfig) -> str:
    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "openai package is required for CP-Agent runtime. Install dependencies first."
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
