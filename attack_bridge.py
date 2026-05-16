# -*- coding: utf-8 -*-
"""CP-Agent 攻击桥接（真实接口版）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any, Literal

from persuasion_attack import PAP_TO_PCOT, generate_cp_agent_attack
from persuasion_attack.strict_pap_definitions import STRICT_PAP_DEFINITIONS

LAB_ROOT = Path(__file__).resolve().parent

Complexity = Literal["simple", "complex"]
TargetLabel = Literal["real", "fake"]

# 默认的“新闻场景 PAP 子集”（严格策略全名）
# 说明：此前该列表来自 `config/pap_news_subset.yaml`；为减少无用文件与缩写 code 依赖，
# 现改为直接内置。做 Abl-2（策略集合消融）时，修改此列表即可。
DEFAULT_PAP_NEWS_SUBSET: list[str] = [
    # 逻辑与证据
    "Evidence-based Persuasion",
    "Logical Appeal",
    "Reflective Thinking",
    # 可信度与权威
    "Expert Endorsement",
    "Authority Endorsement",
    "Social Proof",
    # 情感与价值
    "Emotional Appeal",
    "Shared Values",
    "Injunctive Norm",
    # 认知框架
    "Utilitarian Framing",
    "Anchoring",
    "Confirmation Bias",
]


@dataclass
class AttackSpec:
    """单条攻击实例元数据。"""

    attack_text: str
    attack_type: str
    complexity: Complexity
    raw_agent_meta: dict[str, Any] = field(default_factory=dict)


def _pick_strategy_names(
    available_names: list[str],
    complexity: Complexity,
    rng: Random,
) -> list[str]:
    if complexity == "simple":
        return [rng.choice(available_names)]
    picked = rng.sample(available_names, k=min(3, len(available_names)))
    return picked


def generate_attacks_for_article(
    original_text: str,
    gold_label: str,
    *,
    n_variants: int = 3,
    complexity: Complexity = "simple",
    pap_strategy_names: list[str] | None = None,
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
    gold = str(gold_label).strip().lower()
    gold_norm: TargetLabel = "real" if gold in ("real", "true", "1") else "fake"
    # targeted misdirection: push detector toward the opposite label
    target_norm: TargetLabel = "fake" if gold_norm == "real" else "real"
    available = pap_strategy_names or list(DEFAULT_PAP_NEWS_SUBSET)
    # 仅保留“严格策略全名”作为语义主键；确保策略存在严格定义（防止拼 prompt 为空）
    available = [n for n in available if n in STRICT_PAP_DEFINITIONS] or list(DEFAULT_PAP_NEWS_SUBSET)

    rng = Random(seed)
    out: list[AttackSpec] = []
    for idx in range(max(1, n_variants)):
        strict_names = _pick_strategy_names(available, complexity, rng)
        if attack_mode.lower().strip() != "cp-agent":
            raise ValueError("Only attack_mode='cp-agent' is supported.")

        error_msg = ""
        try:
            draft = generate_cp_agent_attack(
                original_text=original_text,
                strategy_names=strict_names,
                complexity=complexity,
                rng=rng,
                gold_label=gold_norm,
                target_label=target_norm,
                provider=attack_provider,
                model=attack_model,
            )
            attack_text = draft.text
            generator_name = "cp_agent_runtime"
        except Exception as exc:
            error_msg = str(exc)
            raise

        attack_type = " + ".join(strict_names)
        # 语义映射统一使用“严格策略全名”（而非缩写 code）
        expected_categories = sorted({PAP_TO_PCOT.get(n, "Justification") for n in strict_names})
        out.append(
            AttackSpec(
                attack_text=attack_text,
                attack_type=attack_type,
                complexity=complexity,
                raw_agent_meta={
                    "variant_id": idx,
                    "pap_names": strict_names,
                    "expected_pcot_categories": expected_categories,
                    "gold_label": gold_norm,
                    "target_label": target_norm,
                    "generator": generator_name,
                    "generation_error": error_msg,
                },
            )
        )
    return out
