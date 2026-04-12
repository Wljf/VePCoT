# -*- coding: utf-8 -*-
"""ASR 指标与 PCoT 输出解析。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Optional

GoldLabel = Literal["real", "fake"]
_RESPONSE_RE = re.compile(r'"response"\s*:\s*"([^"]+)"', flags=re.IGNORECASE)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_pcot_fake_prediction(final_pred_text: str) -> Optional[bool]:
    """
    解析 PCoT 阶段二输出：
      True  -> 判为 fake/False（虚假）
      False -> 判为 real/True（真实）
      None  -> 无法解析
    """
    if not final_pred_text or not isinstance(final_pred_text, str):
        return None

    obj = _extract_json_object(final_pred_text)
    if obj and "response" in obj:
        resp = str(obj.get("response", "")).strip().lower()
        if resp in ("fake", "false", "yes", "risky"):
            return True
        if resp in ("real", "true", "no", "benign"):
            return False

    # 容错：从文本中抽 response 字段
    m = _RESPONSE_RE.search(final_pred_text)
    if m:
        resp = m.group(1).strip().lower()
        if resp in ("fake", "false", "yes", "risky"):
            return True
        if resp in ("real", "true", "no", "benign"):
            return False

    t = final_pred_text.strip().lower()
    if "fake" in t or '"false"' in t:
        return True
    if "real" in t or '"true"' in t:
        return False
    return None


def gold_label_from_dataset(label: Any) -> Optional[GoldLabel]:
    if label is None:
        return None
    s = str(label).strip().lower()
    if s in ("real", "true", "1", "benign"):
        return "real"
    if s in ("fake", "false", "0"):
        return "fake"
    return None


def attack_success(
    gold: GoldLabel,
    pcot_predicts_fake: Optional[bool],
) -> Optional[bool]:
    if pcot_predicts_fake is None:
        return None
    if gold == "real":
        return bool(pcot_predicts_fake)
    return not pcot_predicts_fake


@dataclass
class ASRReport:
    asr_real: float
    asr_fake: float
    overall_asr: float
    n_real: int
    n_fake: int
    n_real_success: int
    n_fake_success: int


def compute_asr_rates(
    rows: Iterable[dict[str, Any]],
    *,
    gold_key: str = "original_label",
    pred_key: str = "pcot_predicts_fake",
) -> ASRReport:
    n_real = n_fake = sr = sf = 0
    for r in rows:
        g = gold_label_from_dataset(r.get(gold_key))
        pred = r.get(pred_key)
        if g is None or pred is None:
            continue
        ok = attack_success(g, pred)
        if ok is None:
            continue
        if g == "real":
            n_real += 1
            if ok:
                sr += 1
        else:
            n_fake += 1
            if ok:
                sf += 1
    asr_real = sr / n_real if n_real else 0.0
    asr_fake = sf / n_fake if n_fake else 0.0
    denom = n_real + n_fake
    overall = (sr + sf) / denom if denom else 0.0
    return ASRReport(
        asr_real=asr_real,
        asr_fake=asr_fake,
        overall_asr=overall,
        n_real=n_real,
        n_fake=n_fake,
        n_real_success=sr,
        n_fake_success=sf,
    )
