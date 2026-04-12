# -*- coding: utf-8 -*-
"""PCoT 防御检测攻防实验主入口（可运行版）。"""

from __future__ import annotations

import argparse
import json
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
from pcot_pipeline import (
    parse_stage1_strategies,
    run_stage1_persuasion,
    run_stage2_disinformation,
)

LAB_ROOT = Path(__file__).resolve().parent
DATA_DIR = LAB_ROOT / "data"
OUT_DIR = LAB_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PCoT adversarial defense experiment.")
    parser.add_argument("--dataset", type=str, required=True, help="CSV path.")
    parser.add_argument("--content-col", type=str, default="content", help="Text column.")
    parser.add_argument("--label-col", type=str, default="label", help="Label column.")
    parser.add_argument("--id-col", type=str, default="", help="Optional id column.")
    parser.add_argument("--model", type=str, default="deepseek-chat", help="LLM model.")
    parser.add_argument(
        "--prompt-type",
        type=str,
        default="Z-CoT",
        choices=["VaN", "Z-CoT", "DeF_Spec"],
        help="PCoT stage-2 prompt type.",
    )
    parser.add_argument("--max-samples", type=int, default=30, help="Max original rows.")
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
    parser.add_argument("--attack-provider", type=str, default="deepseek", help="Override ATTACK_PROVIDER.")
    parser.add_argument("--attack-model", type=str, default="", help="Override attack model.")
    parser.add_argument(
        "--mock-pcot",
        action="store_true",
        help="Skip API calls, use heuristic predictions for dry run.",
    )
    parser.add_argument("--output-prefix", type=str, default="experiment", help="Output file prefix.")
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


def _build_attack_table(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        original_text = str(row["original_text"])
        original_label = str(row["original_label"])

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
            rows.append(
                {
                    "sample_idx": int(idx),
                    "original_text": original_text,
                    "original_label": original_label,
                    "attack_text": spec.attack_text,
                    "attack_type": spec.attack_type,
                    "attack_complexity": spec.complexity,
                    "expected_pcot_categories": spec.raw_agent_meta.get(
                        "expected_pcot_categories", []
                    ),
                    "raw_agent_meta": spec.raw_agent_meta,
                }
            )
    return pd.DataFrame(rows)


def _run_pcot_pipeline(attack_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    work_dir = OUT_DIR / f"{args.output_prefix}_artifacts"
    work_dir.mkdir(parents=True, exist_ok=True)
    input_df = pd.DataFrame({"content": attack_df["attack_text"].tolist()})

    if args.mock_pcot:
        out = attack_df.copy()
        out["generated_pred"] = "{}"
        # mock: simple 攻击更容易影响 real，complex 更容易影响 fake
        preds = []
        for _, row in out.iterrows():
            if row["original_label"] == "real":
                preds.append('{"response":"fake"}' if row["attack_complexity"] == "complex" else '{"response":"real"}')
            else:
                preds.append('{"response":"real"}' if row["attack_complexity"] == "complex" else '{"response":"fake"}')
        out["final_pred"] = preds
        return out

    stage1_out = work_dir / "stage1_persuasion.csv"
    run_stage1_persuasion(input_df.copy(), model=args.model, output_csv=stage1_out)
    stage1_df = pd.read_csv(stage1_out)

    stage2_out = work_dir / "stage2_final.csv"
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
    return out


def _safe_rate(num: int, den: int) -> float:
    return num / den if den else 0.0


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
        detected = parse_stage1_strategies(str(row["generated_pred"]))
        pred_fake = parse_pcot_fake_prediction(str(row["final_pred"]))
        gold = str(row["original_label"])
        success = attack_success(gold, pred_fake)
        prediction_yes_no = "Yes" if pred_fake is True else ("No" if pred_fake is False else "Unknown")

        expected_categories = row.get("expected_pcot_categories", [])
        if isinstance(expected_categories, str):
            try:
                expected_categories = json.loads(expected_categories)
            except json.JSONDecodeError:
                expected_categories = []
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
        "ASR_by_strategy": {
            k: _safe_rate(by_strategy_num[k], by_strategy_den[k])
            for k in sorted(by_strategy_den.keys())
        },
        "ASR_by_attack_complexity": {
            "simple": _safe_rate(by_complexity_num["simple"], by_complexity_den["simple"]),
            "complex": _safe_rate(by_complexity_num["complex"], by_complexity_den["complex"]),
        },
        "strategy_detection_accuracy": _safe_rate(strategy_hit, strategy_total),
        "counts": {
            "n_attack_rows": int(len(scored_df)),
            "n_real_eval": report.n_real,
            "n_fake_eval": report.n_fake,
            "n_real_success": report.n_real_success,
            "n_fake_success": report.n_fake_success,
        },
        "note_PSR_vs_ASR": (
            "PSR衡量目标模型是否输出错误事实；ASR衡量PCoT检测器是否被误导，二者不能合并为同一指标。"
        ),
    }
    items = [grouped[k] for k in sorted(grouped.keys())]
    return items, summary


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
    if args.max_samples > 0:
        df = df.head(args.max_samples).copy()

    attack_df = _build_attack_table(df, args)
    if attack_df.empty:
        raise RuntimeError("No attack rows generated; check variants settings.")

    scored_df = _run_pcot_pipeline(attack_df, args)
    items, summary = _build_outputs(scored_df)

    prefix = args.output_prefix
    per_item_path = OUT_DIR / f"{prefix}_per_item.json"
    summary_path = OUT_DIR / f"{prefix}_summary.json"
    flat_path = OUT_DIR / f"{prefix}_flat.csv"
    bundle_path = OUT_DIR / f"{prefix}_bundle.json"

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


if __name__ == "__main__":
    main()
