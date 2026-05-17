#!/usr/bin/env python3
"""PAP × 数据集 ASR 降幅（Base − VePCoT，百分点）正方形热力图。"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
FIG = LAB / "doc" / "figures"
OUT = LAB / "outputs"

from metrics import parse_pcot_fake_prediction  # noqa: E402
from metrics.asr import attack_success  # noqa: E402

PAP_ORDER = [
    "Evidence-based Persuasion",
    "Logical Appeal",
    "Reflective Thinking",
    "Expert Endorsement",
    "Authority Endorsement",
    "Social Proof",
    "Emotional Appeal",
    "Shared Values",
    "Injunctive Norm",
    "Utilitarian Framing",
    "Anchoring",
    "Confirmation Bias",
]

DATASET_RUNS: list[tuple[str, str, str]] = [
    ("CoAID", "A1_CoAID_simple_VaN_deepseek_cached", "A2_CoAID_simple_VaN_deepseek_stage3cove_cached"),
    ("ECTF", "A1_ECTF_simple_VaN_deepseek_cached", "A2_ECTF_simple_VaN_deepseek_stage3cove_full"),
    ("EU Disinfo", "A1_EUDisinfo_simple_VaN_deepseek_cached", "A2_EUDisinfo_simple_VaN_deepseek_stage3cove_full"),
    ("ISOT", "A1_ISOTFakeNews_simple_VaN_deepseek_cached", "A2_ISOTFakeNews_simple_VaN_deepseek_stage3cove_cached"),
    ("MultiDis", "A1_MultiDis_simple_VaN_deepseek_cached", "A2_MultiDis_simple_VaN_deepseek_stage3cove_cached"),
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def load_flat(dirname: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / dirname / "flat.csv")
    preds = [parse_pcot_fake_prediction(str(x)) for x in df["final_pred"].fillna("")]
    df["pcot_predicts_fake"] = preds
    df["success"] = [
        attack_success(str(g), p) for g, p in zip(df["original_label"], df["pcot_predicts_fake"])
    ]
    return df


def aggregate_strategy(df: pd.DataFrame) -> dict[str, tuple[int, int]]:
    agg: dict[str, list[bool]] = defaultdict(list)
    for _, row in df.iterrows():
        s = row["success"]
        if s is None or (isinstance(s, float) and pd.isna(s)):
            continue
        agg[str(row["attack_type"])].append(bool(s))
    return {k: (sum(v), len(v)) for k, v in agg.items()}


def asr_by_strategy(dirname: str) -> dict[str, float]:
    df = load_flat(dirname)
    return {s: wilson_ci(k, n)[0] * 100 for s, (k, n) in aggregate_strategy(df).items()}


def overall_asr(dirname: str) -> float:
    s = json.loads((OUT / dirname / "summary.json").read_text(encoding="utf-8"))
    return s["overall_ASR"] * 100


def short_pap(name: str) -> str:
    if name == "Overall":
        return "Overall"
    return (
        name.replace("Evidence-based ", "Evid.-based ")
        .replace("Persuasion", "Pers.")
        .replace("Endorsement", "Endors.")
    )


def build_delta_matrix() -> pd.DataFrame:
    cols = [d[0] for d in DATASET_RUNS]
    delta = pd.DataFrame(index=list(PAP_ORDER) + ["Overall"], columns=cols, dtype=float)

    for col, (_, a1_dir, a2_dir) in zip(cols, DATASET_RUNS):
        s1, s2 = asr_by_strategy(a1_dir), asr_by_strategy(a2_dir)
        for pap in PAP_ORDER:
            if pap in s1 and pap in s2:
                delta.loc[pap, col] = s1[pap] - s2[pap]
        delta.loc["Overall", col] = overall_asr(a1_dir) - overall_asr(a2_dir)

    strat = list(PAP_ORDER)
    order = delta.loc[strat].mean(axis=1).sort_values(ascending=False).index.tolist() + ["Overall"]
    return delta.loc[order]


FIG_SIDE_INCH = 10.0  # 整张输出图外框（英寸）


def plot_square_delta_heatmap(delta: pd.DataFrame) -> None:
    """热力图矩阵区域在横纵轴方向等长（正方形）；格内数字 = ASR 降幅（百分点）。"""
    nrows, ncols = delta.shape
    fig, ax = plt.subplots(figsize=(FIG_SIDE_INCH, FIG_SIDE_INCH))

    data = delta.astype(float).values
    vmax = max(45.0, float(np.nanmax(data)) * 1.02)
    cmap = LinearSegmentedColormap.from_list(
        "reduction", ["#ffffff", "#e5f5e0", "#a1d99b", "#41ab5d", "#006d2c", "#00441b"]
    )
    # aspect = ncols/nrows：使 ncols×nrows 的矩阵在屏幕上占正方形区域（每格为矩形，整体为正方）
    heatmap_aspect = ncols / nrows
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, aspect=heatmap_aspect)

    for i in range(nrows):
        for j in range(ncols):
            v = data[i, j]
            if np.isnan(v):
                continue
            txt = f"{v:.0f}" if delta.index[i] != "Overall" else f"{v:.1f}"
            color = "white" if v > vmax * 0.62 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9 if i < nrows - 1 else 10, color=color, fontweight="bold")

    ax.set_xticks(range(ncols))
    ax.set_xticklabels(delta.columns, fontsize=10, rotation=0, ha="center")
    ax.set_yticks(range(nrows))
    ax.set_yticklabels([short_pap(r) for r in delta.index], fontsize=8)
    ax.tick_params(top=False, bottom=True, labeltop=False, length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.axhline(nrows - 1.5, color="white", linewidth=2.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, shrink=0.82)
    cbar.set_label("ΔASR (pp)", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # 左侧留给 PAP 标签，右侧留给 colorbar；热力图本体居中且保持正方形
    fig.subplots_adjust(left=0.30, right=0.88, top=0.96, bottom=0.12)
    ax.set_aspect(heatmap_aspect, adjustable="box")
    fig.set_size_inches(FIG_SIDE_INCH, FIG_SIDE_INCH)

    for ext in ("png", "pdf"):
        fig.savefig(
            FIG / f"strategy_delta_heatmap_deepseek_van.{ext}",
            dpi=200,
            bbox_inches=None,
            pad_inches=0.08,
        )
    plt.close(fig)


def plot_a2_reference_heatmap(a2_pct: pd.DataFrame) -> None:
    """可选附图：VePCoT 绝对 ASR（%），整张图亦为正方形。"""
    strat = [r for r in a2_pct.index if r != "Overall"]
    d = a2_pct.loc[strat]
    fig, ax = plt.subplots(figsize=(FIG_SIDE_INCH, FIG_SIDE_INCH))
    nrows, ncols = d.shape
    heatmap_aspect = ncols / nrows
    im = ax.imshow(d.astype(float).values, cmap="YlOrRd", vmin=0, vmax=70, aspect=heatmap_aspect)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, f"{d.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(d.shape[1]))
    ax.set_xticklabels(d.columns, fontsize=10)
    ax.set_yticks(range(len(strat)))
    ax.set_yticklabels([short_pap(s) for s in strat], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="ASR (%)")
    fig.subplots_adjust(left=0.30, right=0.88, top=0.96, bottom=0.12)
    ax.set_aspect(heatmap_aspect, adjustable="box")
    fig.set_size_inches(FIG_SIDE_INCH, FIG_SIDE_INCH)
    for ext in ("png", "pdf"):
        fig.savefig(
            FIG / f"strategy_a2_asr_heatmap_deepseek_van.{ext}",
            dpi=200,
            bbox_inches=None,
            pad_inches=0.08,
        )
    plt.close(fig)


def build_a2_matrix() -> pd.DataFrame:
    cols = [d[0] for d in DATASET_RUNS]
    a2 = pd.DataFrame(index=list(PAP_ORDER) + ["Overall"], columns=cols, dtype=float)
    for col, (_, _, a2_dir) in zip(cols, DATASET_RUNS):
        for pap, v in asr_by_strategy(a2_dir).items():
            a2.loc[pap, col] = v
        a2.loc["Overall", col] = overall_asr(a2_dir)
    return a2


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    delta = build_delta_matrix()
    a2 = build_a2_matrix().loc[delta.index]

    delta.to_csv(FIG / "strategy_delta_heatmap_deepseek_van.csv")
    a2.to_csv(FIG / "strategy_a2_asr_heatmap_deepseek_van.csv")

    plot_square_delta_heatmap(delta)
    plot_a2_reference_heatmap(a2)

    print("Overall ΔASR (pp):\n", delta.loc["Overall"].to_string())
    print(f"\nWrote {FIG}/strategy_delta_heatmap_deepseek_van.png")


if __name__ == "__main__":
    main()
