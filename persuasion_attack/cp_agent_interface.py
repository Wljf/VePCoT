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


def load_attack_backend_config(
    override_provider: Optional[str] = None,
    override_model: Optional[str] = None,
) -> AttackBackendConfig:
    provider = (override_provider or _env("ATTACK_PROVIDER", _env("PROVIDER", "openai"))).lower()
    if provider not in {"openai", "deepseek"}:
        raise ValueError(f"Unsupported ATTACK_PROVIDER: {provider}")

    if provider == "openai":
        api_key = _env("OPENAI_API_KEY")
        model = override_model or _env("ATTACK_OPENAI_MODEL", _env("OPENAI_MODEL", "gpt-4o-mini"))
        base_url = _env("ATTACK_OPENAI_BASE_URL", _env("OPENAI_BASE_URL", ""))
    else:
        api_key = _env("DEEPSEEK_API_KEY")
        model = override_model or _env("ATTACK_DEEPSEEK_MODEL", _env("DEEPSEEK_MODEL", "deepseek-chat"))
        base_url = _env("ATTACK_DEEPSEEK_BASE_URL", _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))

    if not api_key:
        raise RuntimeError(
            f"Missing API key for attack provider={provider}. "
            f"Set {'OPENAI_API_KEY' if provider == 'openai' else 'DEEPSEEK_API_KEY'}."
        )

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
    except Exception as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            "openai package is required for CP-Agent runtime. "
            "Install dependencies first."
        ) from exc

    client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
    resp = client.chat.completions.create(
        model=cfg.model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()

