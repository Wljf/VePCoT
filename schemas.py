# -*- coding: utf-8 -*-
"""输出 JSON 形状约定（类型提示用，运行时可 dict）。"""

from __future__ import annotations

from typing import List, TypedDict


class AttackRecord(TypedDict, total=False):
    attack_text: str
    attack_type: str
    attack_complexity: str
    pcot_detected_strategies: List[str]
    pcot_prediction: str  # "Yes" / "No" 或与阶段二一致的 real/fake 字符串
    attack_success: bool | None


class ItemRecord(TypedDict, total=False):
    original_text: str
    original_label: str
    attacks: List[AttackRecord]


class SummaryRecord(TypedDict, total=False):
    overall_ASR: float
    ASR_real: float
    ASR_fake: float
    ASR_by_strategy: dict[str, float]
    ASR_by_attack_complexity: dict[str, float]
    strategy_detection_accuracy: float
    counts: dict[str, int]
