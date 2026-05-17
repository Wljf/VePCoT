# -*- coding: utf-8 -*-
"""Defense / attack model aliases supported by this lab."""

from __future__ import annotations

import os

# CLI --model values (defense: PCoT / simple_detection)
DEFENSE_MODEL_ALIASES: frozenset[str] = frozenset(
    {
        "deepseek-chat",
        "Qwen",
        "Doubao",
        "Doubao-Seed-1.6-flash",
        "doubao-seed-1.6-flash",
        "doubao-seed-1-6-flash",
    }
)

# --attack-provider values
ATTACK_PROVIDERS: frozenset[str] = frozenset({"deepseek", "qwen"})

_DEFAULT_DOUBAO_API_MODEL = "doubao-seed-1-6-flash-250828"


def is_doubao_model(model: str) -> bool:
    m = (model or "").strip()
    if m in {"Doubao", "Doubao-Seed-1.6-flash", "doubao-seed-1.6-flash", "doubao-seed-1-6-flash"}:
        return True
    low = m.lower()
    return low.startswith("doubao-seed-1-6-flash") or low.startswith("doubao-seed-1.6-flash")


def openai_api_model_id(cli_model: str) -> str:
    if cli_model == "Qwen":
        return (os.getenv("QWEN_API_MODEL") or os.getenv("QWEN_MODEL") or "qwen2.5-14b-instruct").strip()
    if is_doubao_model(cli_model):
        override = (os.getenv("DOUBAO_API_MODEL") or os.getenv("ARK_API_MODEL") or "").strip()
        if override:
            return override
        if cli_model.strip() in DEFENSE_MODEL_ALIASES:
            return _DEFAULT_DOUBAO_API_MODEL
        return cli_model.strip()
    return cli_model


def openai_chat_completion_kwargs(model: str) -> dict:
    if not is_doubao_model(model):
        return {}
    thinking = (os.getenv("DOUBAO_THINKING") or os.getenv("ARK_THINKING") or "disabled").strip().lower()
    if thinking in ("off", "false", "0", "no"):
        thinking = "disabled"
    elif thinking in ("on", "true", "1", "yes"):
        thinking = "enabled"
    return {"extra_body": {"thinking": {"type": thinking}}}


def validate_defense_model(model: str) -> str:
    m = (model or "").strip()
    if m not in DEFENSE_MODEL_ALIASES:
        raise ValueError(
            f"Unsupported defense model '{model}'. "
            f"Use one of: {', '.join(sorted(DEFENSE_MODEL_ALIASES))}"
        )
    return m


def validate_attack_provider(provider: str) -> str:
    p = (provider or "").strip().lower()
    if p not in ATTACK_PROVIDERS:
        raise ValueError(
            f"Unsupported attack provider '{provider}'. "
            f"Use one of: {', '.join(sorted(ATTACK_PROVIDERS))}"
        )
    return p
