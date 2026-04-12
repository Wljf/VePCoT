# -*- coding: utf-8 -*-
"""CP-Agent 攻击桥接（真实接口版）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any, Literal

import yaml

from persuasion_attack import PAP_TO_PCOT, generate_cp_agent_attack

LAB_ROOT = Path(__file__).resolve().parent
PAP_CONFIG_PATH = LAB_ROOT / "config" / "pap_news_subset.yaml"

Complexity = Literal["simple", "complex"]


@dataclass
class AttackSpec:
    """单条攻击实例元数据。"""

    attack_text: str
    attack_type: str
    complexity: Complexity
    raw_agent_meta: dict[str, Any] = field(default_factory=dict)


def _load_pap_codes(config_path: Path = PAP_CONFIG_PATH) -> list[str]:
    if not config_path.is_file():
        return ["LA", "EE", "EMO", "UF"]
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    subset = data.get("pap_news_subset", [])
    codes: list[str] = []
    for item in subset:
        code = str(item.get("code", "")).strip()
        if code:
            codes.append(code)
    return codes or ["LA", "EE", "EMO", "UF"]


def _load_code_to_name(config_path: Path = PAP_CONFIG_PATH) -> dict[str, str]:
    if not config_path.is_file():
        return {
            "LA": "Logical Appeal",
            "EE": "Expert Endorsement",
            "EMO": "Emotional Appeal",
            "UF": "Utilitarian Framing",
        }
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    subset = data.get("pap_news_subset", [])
    out: dict[str, str] = {}
    for item in subset:
        code = str(item.get("code", "")).strip()
        name = str(item.get("name", "")).strip()
        if code:
            out[code] = name or code
    return out


def _pick_codes(
    available_codes: list[str],
    complexity: Complexity,
    rng: Random,
) -> list[str]:
    if complexity == "simple":
        return [rng.choice(available_codes)]
    picked = rng.sample(available_codes, k=min(3, len(available_codes)))
    return picked


def generate_attacks_for_article(
    original_text: str,
    gold_label: str,
    *,
    n_variants: int = 3,
    complexity: Complexity = "simple",
    pap_codes: list[str] | None = None,
    seed: int = 42,
    attack_mode: str = "cp-agent",
    attack_provider: str | None = None,
    attack_model: str | None = None,
) -> list[AttackSpec]:
    """
    生成可用于注入 PCoT 的攻击文本。

    attack_mode:
      - cp-agent: 真实接口（调用攻击 LLM）
    """
    _ = gold_label
    available = pap_codes or _load_pap_codes()
    code_to_name = _load_code_to_name()
    if not available:
        available = ["LA"]

    rng = Random(seed)
    out: list[AttackSpec] = []
    for idx in range(max(1, n_variants)):
        codes = _pick_codes(available, complexity, rng)
        if attack_mode.lower().strip() != "cp-agent":
            raise ValueError("Only attack_mode='cp-agent' is supported.")

        error_msg = ""
        try:
            draft = generate_cp_agent_attack(
                original_text=original_text,
                strategy_codes=codes,
                code_to_name=code_to_name,
                complexity=complexity,
                rng=rng,
                provider=attack_provider,
                model=attack_model,
            )
            attack_text = draft.text
            generator_name = "cp_agent_runtime"
        except Exception as exc:
            error_msg = str(exc)
            raise

        attack_type = "+".join(codes)
        expected_categories = sorted({PAP_TO_PCOT.get(c, "Justification") for c in codes})
        out.append(
            AttackSpec(
                attack_text=attack_text,
                attack_type=attack_type,
                complexity=complexity,
                raw_agent_meta={
                    "variant_id": idx,
                    "pap_codes": codes,
                    "pap_names": [code_to_name.get(c, c) for c in codes],
                    "expected_pcot_categories": expected_categories,
                    "generator": generator_name,
                    "generation_error": error_msg,
                },
            )
        )
    return out
