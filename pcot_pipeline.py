# -*- coding: utf-8 -*-
"""
PCoT 严格两阶段：依赖全部来自本目录下 ``pcot_bundle/``（不 import 仓库外 PCoT-master）。

使用前：``ensure_pcot_bundle_path()`` 会将 ``pcot_bundle`` 加入 sys.path，使得
``from utils.utils import ...`` 与上游 PCoT 脚本行为一致。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

LAB_ROOT = Path(__file__).resolve().parent
PCOT_BUNDLE = LAB_ROOT / "pcot_bundle"
STAGE1_PROMPTS = PCOT_BUNDLE / "prompts" / "persuasion_knowledge_infusion.yaml"
STAGE2_PROMPTS = PCOT_BUNDLE / "prompts" / "pcot_final_step.yaml"
SIMPLE_DETECTION_PROMPTS = PCOT_BUNDLE / "prompts" / "simple_detection.yaml"
ONE_STEP_PCOT_PROMPTS = PCOT_BUNDLE / "prompts" / "one_prompt.yaml"


def ensure_pcot_bundle_path() -> None:
    """将 pcot_bundle 置于 sys.path 首位，供 ``utils.utils`` 导入。"""
    p = str(PCOT_BUNDLE.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def run_stage1_persuasion(
    dataframe: Any,
    model: str,
    output_csv: Path,
) -> None:
    """阶段一：说服分析 → 列 ``generated_pred``。"""
    ensure_pcot_bundle_path()
    from utils.utils import (
        load_prompts_persuasion_knowledge_infusion,
        process_text,
    )

    system_prompt, user_prompt = load_prompts_persuasion_knowledge_infusion(
        str(STAGE1_PROMPTS), method_type="pcot_one_detailed_multistep"
    )
    process_text(dataframe, model, str(output_csv), system_prompt, user_prompt)


def run_stage2_disinformation(
    dataframe_with_generated_pred: Any,
    model: str,
    output_csv: Path,
    prompt_type: str = "Z-CoT",
    persuasion_column: str = "generated_pred",
) -> None:
    """阶段二：parallel_pcot → 列 ``final_pred``。"""
    ensure_pcot_bundle_path()
    from utils.utils import (
        load_prompts_pcot_one_multistep,
        parallel_pcot,
        sequential_pcot_claude,
    )

    system_prompt, user_part_1, user_part_2 = load_prompts_pcot_one_multistep(
        str(STAGE2_PROMPTS),
        method_type="pcot_one_detailed_multistep",
        prompt_type=prompt_type,
    )
    if model != "claude-3-haiku-20240307":
        parallel_pcot(
            dataframe_with_generated_pred,
            method_type="pcot_one_detailed_multistep",
            col_with_content="content",
            generated_persuasion_analysis=persuasion_column,
            column="final_pred",
            filename=str(output_csv),
            model=model,
            system_prompt=system_prompt,
            user_part_1=user_part_1,
            user_part_2=user_part_2,
        )
    else:
        sequential_pcot_claude(
            dataframe_with_generated_pred,
            col_with_content="content",
            generated_persuasion_analysis=persuasion_column,
            column="final_pred",
            filename=str(output_csv),
            model=model,
            system_prompt=system_prompt,
            user_part_1=user_part_1,
            user_part_2=user_part_2,
        )


def run_simple_detection(
    dataframe: Any,
    model: str,
    output_csv: Path,
    prompt_type: str = "Z-CoT",
) -> None:
    """Baseline：不使用 persuasion，上来就做真假检测（输出列名由上游 `process_text` 固定为 `generated_pred`）。"""
    ensure_pcot_bundle_path()
    from utils.utils import (
        load_prompts_simple_detection,
        process_text,
    )

    system_prompt, user_prompt = load_prompts_simple_detection(
        str(SIMPLE_DETECTION_PROMPTS), prompt_type=prompt_type
    )

    process_text(dataframe, model, str(output_csv), system_prompt, user_prompt)


def run_pcot_single_step_with_persuasion(
    dataframe: Any,
    model: str,
    output_csv: Path,
    prompt_type: str = "Z-CoT",
) -> None:
    """
    与 PCoT-master 的 ``simple_detection_with_persuasion`` 对齐的单步 PCoT：

    - prompts: ``prompts/one_prompt.yaml``
    - method: ``simple_detection_with_persuasion``（见 ``simple_detection_and_persuasion_step.py``）
    - 输出列：仍由 ``process_text`` 写入 ``generated_pred``（与上游脚本一致）
    """
    ensure_pcot_bundle_path()
    from utils.utils import (
        load_prompts_simple_detection,
        process_text,
    )

    system_prompt, user_prompt = load_prompts_simple_detection(
        str(ONE_STEP_PCOT_PROMPTS), prompt_type=prompt_type
    )
    process_text(dataframe, model, str(output_csv), system_prompt, user_prompt)


def parse_stage1_strategies(generated_pred: str) -> list[str]:
    """
    从阶段一 JSON 字符串中抽取 is_used 为 Yes 的键名（PCoT 六类字段名）。
    若解析失败返回空列表。
    """
    if not generated_pred or not isinstance(generated_pred, str):
        return []
    try:
        obj = json.loads(generated_pred)
    except json.JSONDecodeError:
        # 模型有时输出带前后缀，尝试截取第一个 { 到最后一个 }
        start, end = generated_pred.find("{"), generated_pred.rfind("}")
        if start == -1 or end <= start:
            return []
        try:
            obj = json.loads(generated_pred[start : end + 1])
        except json.JSONDecodeError:
            return []
    if not isinstance(obj, dict):
        return []
    out: list[str] = []
    persuasion = obj.get("persuasion")
    if isinstance(persuasion, dict):
        iterable = persuasion.items()
    else:
        iterable = obj.items()
    for k, v in iterable:
        if isinstance(v, dict) and str(v.get("is_used", "")).strip().lower() in (
            "yes",
            "true",
        ):
            out.append(k)
    return out
