# -*- coding: utf-8 -*-
"""
Stage 3 — Chain-of-Verification (CoVe) for PCoT.

独立模块：与 ``pcot_pipeline.py`` 两阶段解耦，便于实验后整段删除。
启用方式：``run_experiment.py --enable-stage3-cove``（仅 ``--detector pcot`` 且非 one-step 时）。

输入：与 ``stage2_final.csv`` 对齐的 DataFrame，需含 ``content``、``generated_pred``、``final_pred``（阶段二输出作 baseline）。
输出：写回 ``final_pred``（验证后终判）、``stage2_pred``（保留原阶段二）、``stage3_cove_raw``（完整模型输出）。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import concurrent.futures
import pandas as pd
import yaml
from tqdm import tqdm

LAB_ROOT = Path(__file__).resolve().parent
PCOT_BUNDLE = LAB_ROOT / "pcot_bundle"
STAGE3_PROMPTS = PCOT_BUNDLE / "prompts" / "stage3_cove_verification.yaml"

_PLACEHOLDER_ARTICLE = "<<<ARTICLE>>>"
_PLACEHOLDER_PERSUASION = "<<<PERSUASION_ANALYSIS>>>"
_PLACEHOLDER_BASELINE = "<<<BASELINE_STAGE2_OUTPUT>>>"


def _ensure_pcot_bundle_path() -> None:
    p = str(PCOT_BUNDLE.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def load_prompts_stage3_cove(prompts_file_path: str, prompt_type: str) -> tuple[str, str]:
    with open(prompts_file_path, "r", encoding="utf-8") as file:
        prompts = yaml.safe_load(file)
    block = prompts.get("CoVe_Stage3") or {}
    if prompt_type not in block:
        raise ValueError(f"prompt_type '{prompt_type}' not found in {prompts_file_path}")
    entry = block[prompt_type]
    return str(entry["system"]), str(entry["user"])


def _build_user_prompt(template: str, article: str, persuasion: str, baseline: str) -> str:
    return (
        template.replace(_PLACEHOLDER_ARTICLE, article)
        .replace(_PLACEHOLDER_PERSUASION, persuasion)
        .replace(_PLACEHOLDER_BASELINE, baseline)
    )


def _call_llm(model: str, system_prompt: str, user_text: str) -> str:
    _ensure_pcot_bundle_path()
    from utils.utils import (
        TEMPERATURE,
        client_instance,
        create_openai_chat_completion,
        generate_with_google_genai,
        gemini_api_model_name,
        is_gemini_native_cli_model,
        openai_completion_text,
    )

    if is_gemini_native_cli_model(model):
        return (generate_with_google_genai(gemini_api_model_name(model), system_prompt, user_text) or "").strip()

    if model == "claude-3-haiku-20240307":
        client = client_instance(model=model)
        completion = client.messages.create(
            model=model,
            max_tokens=4096,
            temperature=TEMPERATURE,
            system=system_prompt,
            messages=[{"role": "user", "content": user_text}],
        )
        return (completion.content[0].text or "").strip()

    client = client_instance(model=model)
    completion = create_openai_chat_completion(
        client,
        model,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        context="stage3_cove",
    )
    return openai_completion_text(completion)


def _finalize_pred(raw: str, stage2_fallback: str) -> str:
    from metrics import parse_pcot_fake_prediction

    pred = parse_pcot_fake_prediction(raw)
    if pred is True:
        return '{"response":"fake"}'
    if pred is False:
        return '{"response":"real"}'
    fb = (stage2_fallback or "").strip()
    if fb:
        return fb
    return (raw or "").strip()


def _process_one_row(
    index: int,
    article: str,
    persuasion: str,
    baseline: str,
    model: str,
    dataframe: pd.DataFrame,
    system_prompt: str,
    user_template: str,
) -> tuple[int | None, str | None]:
    try:
        user_text = _build_user_prompt(user_template, article, persuasion, baseline)
        raw = _call_llm(model, system_prompt, user_text)
        final_s = _finalize_pred(raw, baseline)
        dataframe.iloc[index, dataframe.columns.get_loc("stage3_user_prompt")] = user_text
        dataframe.iloc[index, dataframe.columns.get_loc("stage3_cove_raw")] = raw
        dataframe.iloc[index, dataframe.columns.get_loc("final_pred")] = final_s
        return index, raw
    except Exception as e:
        print(f"[stage3_cove] Error row {index}: {e}", flush=True)
        time.sleep(2)
        return None, None


def run_stage3_cove_verification(
    dataframe: Any,
    model: str,
    output_csv: Path,
    *,
    prompt_type: str = "Z-CoT",
) -> None:
    """
    对已完成阶段二的 ``dataframe`` 运行 CoVe，覆盖 ``final_pred``，并写入 ``stage2_pred``、``stage3_cove_raw``。
    """
    _ensure_pcot_bundle_path()
    df = dataframe.copy()
    if "content" not in df.columns or "generated_pred" not in df.columns or "final_pred" not in df.columns:
        raise ValueError("stage3_cove requires columns: content, generated_pred, final_pred")

    # 冻结阶段二输出，供分析与 CoVe baseline（无论调用方是否已带该列）
    df["stage2_pred"] = df["final_pred"].fillna("").astype(str)

    df["stage3_user_prompt"] = ""
    df["stage3_cove_raw"] = ""

    system_prompt, user_template = load_prompts_stage3_cove(str(STAGE3_PROMPTS), prompt_type=prompt_type)

    os.makedirs(output_csv.parent, exist_ok=True)

    if model == "claude-3-haiku-20240307":
        start_time = time.time()
        request_count = 0
        for it in tqdm(range(len(df)), desc="stage3_cove"):
            row = df.iloc[it]
            _process_one_row(
                it,
                str(row["content"]),
                str(row.get("generated_pred", "")),
                str(row.get("stage2_pred", "")),
                model,
                df,
                system_prompt,
                user_template,
            )
            request_count += 1
            if request_count >= 50:
                elapsed = time.time() - start_time
                if elapsed < 60:
                    time.sleep(60 - elapsed)
                request_count = 0
                start_time = time.time()
    else:
        from utils.utils import _thread_pool_max_workers_for_model

        max_workers = _thread_pool_max_workers_for_model(model)
        futures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for it in range(len(df)):
                row = df.iloc[it]
                futures.append(
                    ex.submit(
                        _process_one_row,
                        it,
                        str(row["content"]),
                        str(row.get("generated_pred", "")),
                        str(row.get("stage2_pred", "")),
                        model,
                        df,
                        system_prompt,
                        user_template,
                    )
                )
            for _ in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="stage3_cove"):
                pass

    df.to_csv(output_csv, index=False)
