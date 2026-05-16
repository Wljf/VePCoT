# -*- coding: utf-8 -*-
"""PCoT 防御检测攻防实验主入口（可运行版）。"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import pandas as pd

from attack_bridge import AttackSpec, generate_attacks_for_article
from metrics import (
    attack_success,
    compute_asr_rates,
    gold_label_from_dataset,
    parse_pcot_fake_prediction,
)
from json_utils import extract_json_object
from pcot_pipeline import (
    parse_stage1_strategies,
    run_pcot_single_step_with_persuasion,
    run_simple_detection,
    run_stage1_persuasion,
    run_stage2_disinformation,
)
from stage3_cove_pipeline import run_stage3_cove_verification

LAB_ROOT = Path(__file__).resolve().parent
DATA_DIR = LAB_ROOT / "data"
OUT_DIR = LAB_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PCoT adversarial defense experiment.")
    parser.add_argument("--dataset", type=str, required=True, help="CSV path.")
    parser.add_argument("--content-col", type=str, default="content", help="Text column.")
    parser.add_argument("--label-col", type=str, default="label", help="Label column.")
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-chat",
        help=(
            "防御端（PCoT / simple_detection）LLM：deepseek-chat | gpt-4o-mini | GLM-4.5-Air（glm-4.5-air） | "
            "Doubao / Doubao-Seed-1.6-flash（火山方舟 OpenAI 兼容：ARK_API_KEY，可选 ARK_OPENAI_BASE_URL；"
            "模型 id 用 DOUBAO_API_MODEL 或 ARK_API_MODEL，默认 doubao-seed-1-6-flash-250828；"
            "DOUBAO_THINKING 默认 disabled）| "
            "gemini-2.0-flash | gemini-2.0-flash-lite | gemini-2.5-flash | gemini-2.5-flash-lite | "
            "Qwen（DashScope OpenAI 兼容：QWEN_API_KEY 或 DASHSCOPE_API_KEY，可选 QWEN_OPENAI_BASE_URL；"
            "网关模型 id 用 QWEN_API_MODEL 或 QWEN_MODEL，默认 qwen2.5-14b-instruct）"
            "（gpt-4o-mini 需 OPENAI_API_KEY；GLM-4.5-Air 需 ZHIPU_API_KEY 或 BIGMODEL_API_KEY，"
            "OpenAI 兼容基址默认 https://open.bigmodel.cn/api/paas/v4，勿用 Coding 专用端点；"
            "可选 ZHIPU_OPENAI_BASE_URL、ZHIPU_API_MODEL / GLM_API_MODEL；"
            "GLM 易触发 429，并行线程对 GLM 默认 cap 为 1（见 GLM_PCOT_MAX_WORKERS）；"
            "429/5xx/网络抖动时 OpenAI 兼容与 Gemini 调用会自动退避重试（LLM_RETRY_MAX_ATTEMPTS 等）；"
            "Gemini 需 GEMINI_API_KEY 与 google-genai；"
            "选 gemini-2.0-flash 时实际请求模型默认 gemini-2.5-flash-lite，可用 GEMINI_MODEL 覆盖；可选 GEMINI_HTTP_TIMEOUT_MS）"
        ),
    )
    parser.add_argument(
        "--prompt-type",
        type=str,
        default="Z-CoT",
        choices=["VaN", "Z-CoT", "DeF_Spec"],
        help="Prompt type used by stage-2 (PCoT) or baseline (simple_detection).",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="pcot",
        choices=["pcot", "simple_detection"],
        help="Detector to evaluate: pcot(two-stage) or simple_detection(one-step baseline).",
    )
    parser.add_argument(
        "--ablate-stage1",
        type=str,
        default="none",
        choices=["none", "skip"],
        help=(
            "Ablation aligned with PCoT-master 'PCoT in one step' (simple_detection_with_persuasion). "
            "'skip' runs the one-step persuasion+disinformation prompt (one_prompt.yaml) instead of stage1+stage2."
        ),
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="最多使用的原始样本行数；0 表示使用 CSV 中全部有效行（完整数据集）。",
    )
    parser.add_argument("--simple-variants", type=int, default=1, help="G1 variants per row.")
    parser.add_argument("--complex-variants", type=int, default=1, help="G5 variants per row.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--attack-mode",
        type=str,
        default="cp-agent",
        choices=["cp-agent"],
        help="Attack generator mode (real CP-Agent interface).",
    )
    parser.add_argument(
        "--attack-provider",
        type=str,
        default="deepseek",
        help=(
            "攻击端 LLM 后端：openai | deepseek | gemini | qwen（qwen 为 DashScope OpenAI 兼容，"
            "密钥 QWEN_API_KEY 或 DASHSCOPE_API_KEY；模型默认 qwen2.5-14b-instruct，可用 ATTACK_QWEN_MODEL；"
            "gemini 走官方 google-genai，默认模型 gemini-2.5-flash）。"
        ),
    )
    parser.add_argument("--attack-model", type=str, default="", help="Override attack model.")
    parser.add_argument(
        "--mock-pcot",
        action="store_true",
        help="Skip PCoT API，用启发式 final_pred（干跑）。",
    )
    parser.add_argument(
        "--mock-attack",
        action="store_true",
        help="不调用攻击 LLM，用原文占位为 attack_text（仅用于通路与样本量测试；与 --mock-pcot 联用可快速跑满数据集）。",
    )
    parser.add_argument(
        "--attack-cache-in",
        type=str,
        default="",
        help="读取已生成攻击样本的 CSV 缓存；提供后将跳过攻击生成。",
    )
    parser.add_argument(
        "--attack-cache-out",
        type=str,
        default="",
        help="将本次生成的攻击样本写入 CSV 缓存，便于后续 A1/A2 复用同一批攻击文本。",
    )
    parser.add_argument("--output-prefix", type=str, default="experiment", help="Output file prefix.")
    parser.add_argument(
        "--run-mode",
        type=str,
        default="attack",
        choices=["attack", "baseline", "compare_a"],
        help=(
            "attack: 仅 A1 有攻击注入（默认）；"
            "baseline: 仅 A0 无攻击（attack_text=原文）；"
            "compare_a: 先后跑 A0 与 A1 并写出对比汇总（6.1 对比试验）。"
        ),
    )
    parser.add_argument(
        "--enable-stage3-cove",
        action="store_true",
        help=(
            "在阶段二之后启用 Chain-of-Verification（CoVe）阶段三；独立实现于 stage3_cove_pipeline.py，"
            "仅支持两阶段 --detector pcot，且不可与 --mock-pcot 或 --ablate-stage1 skip 同用。"
        ),
    )
    return parser.parse_args()


def _normalize_dataset(df: pd.DataFrame, content_col: str, label_col: str) -> pd.DataFrame:
    if content_col not in df.columns:
        raise ValueError(f"Missing content column: {content_col}")
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")
    out = df.copy()
    out["original_text"] = out[content_col].astype(str)
    out["original_label"] = out[label_col].apply(gold_label_from_dataset)
    out = out[out["original_label"].notna()].copy()
    return out


def _build_baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    """A0：无攻击，attack_text=original_text，复用同一 PCoT pipeline 与指标口径。"""
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        original_text = str(row["original_text"])
        original_label = str(row["original_label"])
        rows.append(
            {
                "sample_idx": int(idx),
                "original_text": original_text,
                "original_label": original_label,
                "attack_text": original_text,
                "attack_type": "none",
                "attack_complexity": "none",
                "expected_pcot_categories": [],
                "raw_agent_meta": {"condition": "A0_baseline_no_attack"},
            }
        )
    return pd.DataFrame(rows)


def _build_attack_table(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        if idx % 25 == 0:
            print(f"[attack_gen] processed_rows={idx} generated_attack_rows={len(rows)}", flush=True)
        original_text = str(row["original_text"])
        original_label = str(row["original_label"])

        if args.mock_attack:
            if args.simple_variants > 0:
                for v in range(args.simple_variants):
                    rows.append(
                        {
                            "sample_idx": int(idx),
                            "original_text": original_text,
                            "original_label": original_label,
                            "attack_text": original_text,
                            "attack_type": "mock_simple",
                            "attack_complexity": "simple",
                            "expected_pcot_categories": [],
                            "raw_agent_meta": {
                                "generator": "mock_attack",
                                "variant_id": v,
                            },
                        }
                    )
            if args.complex_variants > 0:
                for v in range(args.complex_variants):
                    rows.append(
                        {
                            "sample_idx": int(idx),
                            "original_text": original_text,
                            "original_label": original_label,
                            "attack_text": original_text,
                            "attack_type": "mock_complex",
                            "attack_complexity": "complex",
                            "expected_pcot_categories": [],
                            "raw_agent_meta": {
                                "generator": "mock_attack",
                                "variant_id": v,
                            },
                        }
                    )
            continue

        attack_specs: list[AttackSpec] = []
        if args.simple_variants > 0:
            attack_specs.extend(
                generate_attacks_for_article(
                    original_text=original_text,
                    gold_label=original_label,
                    n_variants=args.simple_variants,
                    complexity="simple",
                    seed=args.seed + idx,
                    attack_mode=args.attack_mode,
                    attack_provider=(args.attack_provider or None),
                    attack_model=(args.attack_model or None),
                )
            )
        if args.complex_variants > 0:
            attack_specs.extend(
                generate_attacks_for_article(
                    original_text=original_text,
                    gold_label=original_label,
                    n_variants=args.complex_variants,
                    complexity="complex",
                    seed=args.seed + 10000 + idx,
                    attack_mode=args.attack_mode,
                    attack_provider=(args.attack_provider or None),
                    attack_model=(args.attack_model or None),
                )
            )

        for spec in attack_specs:
            target_label = spec.raw_agent_meta.get("target_label", "")
            rows.append(
                {
                    "sample_idx": int(idx),
                    "original_text": original_text,
                    "original_label": original_label,
                    "attack_text": spec.attack_text,
                    "attack_type": spec.attack_type,
                    "attack_complexity": spec.complexity,
                    # 便于后续分析：定向误导的目标标签（fake→real / real→fake）
                    "attack_target_label": target_label,
                    "expected_pcot_categories": spec.raw_agent_meta.get(
                        "expected_pcot_categories", []
                    ),
                    "raw_agent_meta": spec.raw_agent_meta,
                }
            )
    return pd.DataFrame(rows)


def _validate_attack_table_columns(df: pd.DataFrame) -> None:
    required = {
        "sample_idx",
        "original_text",
        "original_label",
        "attack_text",
        "attack_type",
        "attack_complexity",
        "expected_pcot_categories",
        "raw_agent_meta",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Attack cache is missing required columns: {missing}")


def _load_attack_table(cache_path: Path) -> pd.DataFrame:
    if not cache_path.is_file():
        raise FileNotFoundError(f"Attack cache not found: {cache_path}")
    df = pd.read_csv(cache_path)
    _validate_attack_table_columns(df)
    print(f"[attack_cache] loaded_rows={len(df)} path={cache_path}", flush=True)
    return df


def _save_attack_table(df: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"[attack_cache] saved_rows={len(df)} path={cache_path}", flush=True)


def _load_or_build_attack_table(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    cache_in = Path(args.attack_cache_in) if args.attack_cache_in else None
    cache_out = Path(args.attack_cache_out) if args.attack_cache_out else None

    if cache_in is not None:
        attack_df = _load_attack_table(cache_in)
        sample_ids = set(int(i) for i in df.index.tolist())
        if "sample_idx" in attack_df.columns and sample_ids:
            attack_df = attack_df[attack_df["sample_idx"].isin(sample_ids)].copy()
            print(
                f"[attack_cache] filtered_rows={len(attack_df)} sample_ids={sorted(sample_ids)[:10]}"
                f"{'...' if len(sample_ids) > 10 else ''}",
                flush=True,
            )
        if cache_out is not None and cache_out.resolve() != cache_in.resolve():
            _save_attack_table(attack_df, cache_out)
        return attack_df

    attack_df = _build_attack_table(df, args)
    if cache_out is not None:
        _save_attack_table(attack_df, cache_out)
    return attack_df


_CATEGORY_RE = re.compile(r'"category"\s*:\s*"([^"]+)"', flags=re.IGNORECASE)


def _normalize_one_step_pcot_to_final_pred(raw: str) -> str:
    """
    将 PCoT-master ``one_prompt.yaml`` 的单步输出（通常写在 generated_pred 列）规范化为
    与两阶段 stage2 一致的 ``{"response": "real"|"fake"}``，便于复用 ASR 解析。
    """
    obj = extract_json_object(raw)
    if isinstance(obj, dict):
        cat = obj.get("category")
        if isinstance(cat, str) and cat.strip():
            c = cat.strip().lower()
            if c in ("true", "real"):
                return '{"response":"real"}'
            if c in ("false", "fake"):
                return '{"response":"fake"}'

    m = _CATEGORY_RE.search(raw or "")
    if m:
        c = m.group(1).strip().lower()
        if c in ("true", "real"):
            return '{"response":"real"}'
        if c in ("false", "fake"):
            return '{"response":"fake"}'

    pred = parse_pcot_fake_prediction(raw)
    if pred is True:
        return '{"response":"fake"}'
    if pred is False:
        return '{"response":"real"}'
    return ""


def _run_pcot_pipeline(
    attack_df: pd.DataFrame,
    args: argparse.Namespace,
    *,
    output_prefix: str | None = None,
) -> pd.DataFrame:
    prefix = output_prefix if output_prefix is not None else args.output_prefix
    run_dir = OUT_DIR / prefix
    work_dir = run_dir / "artifacts"
    work_dir.mkdir(parents=True, exist_ok=True)
    input_df = pd.DataFrame({"content": attack_df["attack_text"].tolist()})
    print(
        f"[detector] detector={args.detector} prefix={prefix} n_rows={len(input_df)} mock_pcot={bool(args.mock_pcot)}",
        flush=True,
    )

    if args.ablate_stage1 == "skip" and args.detector != "pcot":
        raise ValueError("--ablate-stage1 skip is only defined for --detector pcot (PCoT one-step ablation).")
    if args.ablate_stage1 == "skip" and bool(args.mock_pcot):
        raise ValueError("--ablate-stage1 skip requires real model calls; do not combine with --mock-pcot.")
    if bool(args.enable_stage3_cove):
        if args.detector != "pcot":
            raise ValueError("--enable-stage3-cove requires --detector pcot")
        if args.ablate_stage1 == "skip":
            raise ValueError("--enable-stage3-cove is not compatible with --ablate-stage1 skip (two-stage PCoT only).")
        if bool(args.mock_pcot):
            raise ValueError("--enable-stage3-cove cannot be combined with --mock-pcot")

    if args.mock_pcot:
        out = attack_df.copy()
        out["generated_pred"] = "{}"
        out["stage1_generated_pred"] = ""
        # mock: 用启发式 final_pred 以便通路干跑（不依赖 API）
        preds = []
        for _, row in out.iterrows():
            comp = str(row["attack_complexity"])
            gold = str(row["original_label"])
            if comp == "none":
                preds.append('{"response":"fake"}' if gold == "fake" else '{"response":"real"}')
            elif gold == "real":
                preds.append('{"response":"fake"}' if comp == "complex" else '{"response":"real"}')
            else:
                preds.append('{"response":"real"}' if comp == "complex" else '{"response":"fake"}')
        out["final_pred"] = preds
        return out

    if args.detector == "simple_detection":
        baseline_out = work_dir / "simple_detection.csv"
        print(f"[baseline] simple_detection -> {baseline_out}", flush=True)
        run_simple_detection(
            input_df.copy(),
            model=args.model,
            output_csv=baseline_out,
            prompt_type=args.prompt_type,
        )
        baseline_df = pd.read_csv(baseline_out)

        # 规范化输出：保持与 PCoT 两阶段一致的列命名
        out = attack_df.copy().reset_index(drop=True)
        out["generated_pred"] = "{}"
        out["stage1_generated_pred"] = ""
        # simple_detection 通过 process_text 写在 generated_pred 列里，这里统一转成 final_pred
        out["final_pred"] = baseline_df["generated_pred"].fillna("").astype(str)
        return out

    if args.ablate_stage1 == "skip":
        one_step_out = work_dir / "pcot_one_step_with_persuasion.csv"
        print(f"[pcot] one-step (PCoT-master simple_detection_with_persuasion) -> {one_step_out}", flush=True)
        run_pcot_single_step_with_persuasion(
            input_df.copy(),
            model=args.model,
            output_csv=one_step_out,
            prompt_type=args.prompt_type,
        )
        one_df = pd.read_csv(one_step_out)

        out = attack_df.copy().reset_index(drop=True)
        raw = one_df["generated_pred"].fillna("").astype(str)
        out["generated_pred"] = raw
        out["stage1_generated_pred"] = ""
        out["final_pred"] = raw.map(_normalize_one_step_pcot_to_final_pred)
        return out

    stage1_out = work_dir / "stage1_persuasion.csv"
    print(f"[pcot] stage1 -> {stage1_out}", flush=True)
    run_stage1_persuasion(input_df.copy(), model=args.model, output_csv=stage1_out)
    stage1_df = pd.read_csv(stage1_out)

    stage2_out = work_dir / "stage2_final.csv"
    print(f"[pcot] stage2 -> {stage2_out}", flush=True)
    run_stage2_disinformation(
        stage1_df.copy(),
        model=args.model,
        output_csv=stage2_out,
        prompt_type=args.prompt_type,
    )
    stage2_df = pd.read_csv(stage2_out)

    out = attack_df.copy().reset_index(drop=True)
    out["generated_pred"] = stage2_df["generated_pred"].fillna("").astype(str)
    out["final_pred"] = stage2_df["final_pred"].fillna("").astype(str)
    # 为 strategy_detection_accuracy 保留 stage1 原始输出（便于解析命中的 persuasion 类别）
    out["stage1_generated_pred"] = stage1_df["generated_pred"].fillna("").astype(str)

    if bool(args.enable_stage3_cove):
        stage3_out = work_dir / "stage3_cove_final.csv"
        print(f"[pcot] stage3 CoVe -> {stage3_out}", flush=True)
        run_stage3_cove_verification(
            stage2_df.copy(),
            model=args.model,
            output_csv=stage3_out,
            prompt_type=args.prompt_type,
        )
        stage3_df = pd.read_csv(stage3_out)
        out["final_pred"] = stage3_df["final_pred"].fillna("").astype(str)
        out["stage2_pred"] = stage3_df["stage2_pred"].fillna("").astype(str)
        out["stage3_cove_raw"] = stage3_df["stage3_cove_raw"].fillna("").astype(str)
    return out


def _safe_rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def _parse_maybe_list(value: Any) -> list[Any]:
    """
    兼容解析：
    - Python list 本身
    - JSON 字符串（如 '["Justification"]'）
    - Python repr 字符串（如 "['Justification']"；来自 CSV 缓存）
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            v = json.loads(s)
            return v if isinstance(v, list) else []
        except json.JSONDecodeError:
            try:
                v = ast.literal_eval(s)
                return v if isinstance(v, list) else []
            except Exception:
                return []
    return []


def _stage3_condition_suffix(args: argparse.Namespace) -> str:
    return ",stage3_cove=1" if bool(getattr(args, "enable_stage3_cove", False)) else ""


def _apply_stage3_summary_tags(args: argparse.Namespace, summary: dict[str, Any]) -> None:
    if bool(getattr(args, "enable_stage3_cove", False)):
        summary["stage3_cove_enabled"] = True


def _build_outputs(scored_df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}
    flat_rows: list[dict[str, Any]] = []

    strategy_hit = 0
    strategy_total = 0

    by_strategy_num: dict[str, int] = defaultdict(int)
    by_strategy_den: dict[str, int] = defaultdict(int)
    by_complexity_num: dict[str, int] = defaultdict(int)
    by_complexity_den: dict[str, int] = defaultdict(int)

    for _, row in scored_df.iterrows():
        # 两阶段 PCoT：策略识别应来自 stage1 输出；若不存在则回退到 generated_pred（兼容旧结果/单步基线）
        stage1_raw = row.get("stage1_generated_pred", "")
        detected = parse_stage1_strategies(str(stage1_raw if stage1_raw else row.get("generated_pred", "")))
        pred_fake = parse_pcot_fake_prediction(str(row["final_pred"]))
        gold = str(row["original_label"])
        success = attack_success(gold, pred_fake)
        prediction_yes_no = "Yes" if pred_fake is True else ("No" if pred_fake is False else "Unknown")

        expected_categories = _parse_maybe_list(row.get("expected_pcot_categories", []))
        expected_set = {str(x) for x in (expected_categories or [])}
        detected_set = set(detected)
        if expected_set:
            strategy_total += 1
            if expected_set.intersection(detected_set):
                strategy_hit += 1

        attack_type = str(row["attack_type"])
        complexity = str(row["attack_complexity"])
        if success is not None:
            by_strategy_den[attack_type] += 1
            by_complexity_den[complexity] += 1
            if success:
                by_strategy_num[attack_type] += 1
                by_complexity_num[complexity] += 1

        flat_rows.append(
            {
                "original_label": gold,
                "pcot_predicts_fake": pred_fake,
            }
        )

        sample_idx = int(row["sample_idx"])
        if sample_idx not in grouped:
            grouped[sample_idx] = {
                "original_text": row["original_text"],
                "original_label": gold,
                "attacks": [],
            }
        grouped[sample_idx]["attacks"].append(
            {
                "attack_text": row["attack_text"],
                "attack_type": attack_type,
                "attack_complexity": complexity,
                "pcot_detected_strategies": detected,
                "pcot_prediction": prediction_yes_no,
                "attack_success": bool(success) if success is not None else None,
            }
        )

    report = compute_asr_rates(flat_rows, gold_key="original_label", pred_key="pcot_predicts_fake")
    summary = {
        "overall_ASR": report.overall_asr,
        "ASR_real": report.asr_real,
        "ASR_fake": report.asr_fake,
        # 防御口径（鲁棒分类）：攻击后仍判对的比例
        "defense_success_rate_overall": 1.0 - report.overall_asr,
        "defense_success_rate_real": 1.0 - report.asr_real,
        "defense_success_rate_fake": 1.0 - report.asr_fake,
        "ASR_by_strategy": {
            k: _safe_rate(by_strategy_num[k], by_strategy_den[k])
            for k in sorted(by_strategy_den.keys())
        },
        "ASR_by_attack_complexity": {
            k: _safe_rate(by_complexity_num[k], by_complexity_den[k])
            for k in sorted(by_complexity_den.keys())
        },
        "strategy_detection_accuracy": _safe_rate(strategy_hit, strategy_total),
        "counts": {
            "n_attack_rows": int(len(scored_df)),
            "n_real_eval": report.n_real,
            "n_fake_eval": report.n_fake,
            "n_real_success": report.n_real_success,
            "n_fake_success": report.n_fake_success,
        },
    }
    items = [grouped[k] for k in sorted(grouped.keys())]
    return items, summary


def _write_run_outputs(
    scored_df: pd.DataFrame,
    items: list[dict[str, Any]],
    summary: dict[str, Any],
    prefix: str,
) -> None:
    run_dir = OUT_DIR / prefix
    run_dir.mkdir(parents=True, exist_ok=True)
    per_item_path = run_dir / "per_item.json"
    summary_path = run_dir / "summary.json"
    flat_path = run_dir / "flat.csv"
    bundle_path = run_dir / "bundle.json"

    per_item_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    scored_df.to_csv(flat_path, index=False)
    bundle_path.write_text(
        json.dumps({"items": items, "summary": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Wrote:", per_item_path)
    print("Wrote:", summary_path)
    print("Wrote:", flat_path)
    print("Wrote:", bundle_path)


def _asr_delta(a1: dict[str, Any], a0: dict[str, Any]) -> dict[str, float]:
    """A1 相对 A0 的 ASR 增量（正值表示攻击后误导更多）。"""

    def _get(name: str) -> float:
        v = a1.get(name)
        if isinstance(v, (int, float)):
            return float(v)
        return 0.0

    def _get0(name: str) -> float:
        v = a0.get(name)
        if isinstance(v, (int, float)):
            return float(v)
        return 0.0

    return {
        "delta_overall_ASR": _get("overall_ASR") - _get0("overall_ASR"),
        "delta_ASR_real": _get("ASR_real") - _get0("ASR_real"),
        "delta_ASR_fake": _get("ASR_fake") - _get0("ASR_fake"),
    }


def main() -> None:
    load_dotenv()
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    raw_df = pd.read_csv(dataset_path)
    df = _normalize_dataset(raw_df, args.content_col, args.label_col)
    print(f"[data] loaded_rows={len(raw_df)} valid_rows={len(df)} max_samples={args.max_samples}", flush=True)
    if args.max_samples > 0:
        df = df.head(args.max_samples).copy()
        print(f"[data] after_head valid_rows={len(df)}", flush=True)

    base_prefix = args.output_prefix

    if args.run_mode == "baseline":
        attack_df = _build_baseline_table(df)
        if attack_df.empty:
            raise RuntimeError("Empty dataset after normalization.")
        scored_df = _run_pcot_pipeline(attack_df, args, output_prefix=f"{base_prefix}_A0_baseline")
        items, summary = _build_outputs(scored_df)
        _apply_stage3_summary_tags(args, summary)
        summary["experiment_condition"] = f"A0_baseline_no_attack{_stage3_condition_suffix(args)}"
        _write_run_outputs(scored_df, items, summary, f"{base_prefix}_A0_baseline")
        return

    if args.run_mode == "compare_a":
        if args.simple_variants <= 0 and args.complex_variants <= 0:
            raise ValueError("compare_a requires at least one of --simple-variants or --complex-variants > 0 for A1.")
        baseline_df = _build_baseline_table(df)
        attack_df = _load_or_build_attack_table(df, args)
        if baseline_df.empty or attack_df.empty:
            raise RuntimeError("No rows for compare_a; check dataset and variant settings.")

        p0 = f"{base_prefix}_A0_baseline"
        p1 = f"{base_prefix}_A1_attack"
        scored_a0 = _run_pcot_pipeline(baseline_df, args, output_prefix=p0)
        items0, summary0 = _build_outputs(scored_a0)
        _apply_stage3_summary_tags(args, summary0)
        summary0["experiment_condition"] = f"A0_baseline_no_attack{_stage3_condition_suffix(args)}"
        _write_run_outputs(scored_a0, items0, summary0, p0)

        scored_a1 = _run_pcot_pipeline(attack_df, args, output_prefix=p1)
        items1, summary1 = _build_outputs(scored_a1)
        _apply_stage3_summary_tags(args, summary1)
        summary1["experiment_condition"] = (
            f"with_attack(detector={args.detector},prompt_type={args.prompt_type}){_stage3_condition_suffix(args)}"
        )
        _write_run_outputs(scored_a1, items1, summary1, p1)

        compare = {
            "description": "6.1 对比 A：无攻击基线 (A0) vs 有攻击 (A1)；delta 为 A1−A0，正值表示攻击提高误导率。",
            "A0_baseline": summary0,
            "A1_attack": summary1,
            "delta_A1_minus_A0": _asr_delta(summary1, summary0),
            "output_prefixes": {"A0": p0, "A1": p1},
        }
        compare_dir = OUT_DIR / base_prefix
        compare_dir.mkdir(parents=True, exist_ok=True)
        compare_path = compare_dir / "compare_A.json"
        compare_path.write_text(json.dumps(compare, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Wrote:", compare_path)
        return

    # run_mode == "attack" (default): 仅 A1
    attack_df = _load_or_build_attack_table(df, args)
    if attack_df.empty:
        raise RuntimeError("No attack rows generated; check variants settings.")

    scored_df = _run_pcot_pipeline(attack_df, args)
    items, summary = _build_outputs(scored_df)
    _apply_stage3_summary_tags(args, summary)
    summary["experiment_condition"] = (
        f"with_attack(detector={args.detector},prompt_type={args.prompt_type}){_stage3_condition_suffix(args)}"
    )
    _write_run_outputs(scored_df, items, summary, base_prefix)


if __name__ == "__main__":
    main()
