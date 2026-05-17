#!/usr/bin/env python3
"""DeepSeek-Chat + VaN：按 PAP 策略对比 A1 vs A2 ASR 柱状图（含 95% Wilson CI）。"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from metrics.asr import attack_success  # noqa: E402
from metrics import parse_pcot_fake_prediction  # noqa: E402
from persuasion_attack.strategy_map import PAP_TO_PCOT  # noqa: E402

OUT = LAB / "outputs"
FIG = LAB / "doc" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# A1 cached 与 A2 使用相同攻击文本（已核对 bundle.json）
PAIRED_RUNS = [
    ("CoAID", "A1_CoAID_simple_VaN_deepseek_cached", "A2_CoAID_simple_VaN_deepseek_stage3cove_cached"),
    ("ECTF", "A1_ECTF_simple_VaN_deepseek_cached", "A2_ECTF_simple_VaN_deepseek_stage3cove_full"),
    ("EUDisinfo", "A1_EUDisinfo_simple_VaN_deepseek_cached", "A2_EUDisinfo_simple_VaN_deepseek_stage3cove_full"),
    ("ISOT", "A1_ISOTFakeNews_simple_VaN_deepseek_cached", "A2_ISOTFakeNews_simple_VaN_deepseek_stage3cove_cached"),
    ("MultiDis", "A1_MultiDis_simple_VaN_deepseek_cached", "A2_MultiDis_simple_VaN_deepseek_stage3cove_cached"),
]

PCOT_COLORS = {
    "Justification": "#4C72B0",
    "Simplification": "#55A868",
    "Call": "#C44E52",
    "Manipulative_wording": "#8172B3",
    "Attack on Reputation": "#CCB974",
    "Distraction": "#64B5CD",
}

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
    path = OUT / dirname / "flat.csv"
    df = pd.read_csv(path)
    preds = []
    for raw in df["final_pred"].fillna(""):
        pred = parse_pcot_fake_prediction(str(raw))
        preds.append(pred)
    df["pcot_predicts_fake"] = preds
    df["success"] = [
        attack_success(str(g), p)
        for g, p in zip(df["original_label"], df["pcot_predicts_fake"])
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


def pool_counts(runs: list[tuple[str, str, str]], arm: int) -> dict[str, tuple[int, int]]:
    pooled: dict[str, list[bool]] = defaultdict(list)
    for _, a1, a2 in runs:
        dirname = a1 if arm == 1 else a2
        df = load_flat(dirname)
        for _, row in df.iterrows():
            s = row["success"]
            if s is None or (isinstance(s, float) and pd.isna(s)):
                continue
            pooled[str(row["attack_type"])].append(bool(s))
    return {k: (sum(v), len(v)) for k, v in pooled.items()}


def build_series(runs: list[tuple[str, str, str]]):
    a1 = pool_counts(runs, 1)
    a2 = pool_counts(runs, 2)
    strategies = [s for s in PAP_ORDER if s in a1 or s in a2]
    rows = []
    for s in strategies:
        k1, n1 = a1.get(s, (0, 0))
        k2, n2 = a2.get(s, (0, 0))
        p1, lo1, hi1 = wilson_ci(k1, n1)
        p2, lo2, hi2 = wilson_ci(k2, n2)
        rows.append(
            {
                "strategy": s,
                "pcot": PAP_TO_PCOT.get(s, "Other"),
                "a1_k": k1,
                "a1_n": n1,
                "a1_asr": p1,
                "a1_lo": lo1,
                "a1_hi": hi1,
                "a2_k": k2,
                "a2_n": n2,
                "a2_asr": p2,
                "a2_lo": lo2,
                "a2_hi": hi2,
                "delta_pp": (p1 - p2) * 100 if n1 and n2 else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    df = df.sort_values("a1_asr", ascending=False).reset_index(drop=True)
    return df


def plot_barplot(df: pd.DataFrame, title: str, out_stem: str):
    n = len(df)
    x = list(range(n))
    w = 0.36
    fig, ax = plt.subplots(figsize=(14, 5.5))

    a1_asr = df["a1_asr"] * 100
    a2_asr = df["a2_asr"] * 100
    a1_err = [
        [max(0, a - lo) * 100 for a, lo in zip(df["a1_asr"], df["a1_lo"])],
        [max(0, hi - a) * 100 for a, hi in zip(df["a1_asr"], df["a1_hi"])],
    ]
    a2_err = [
        [max(0, a - lo) * 100 for a, lo in zip(df["a2_asr"], df["a2_lo"])],
        [max(0, hi - a) * 100 for a, hi in zip(df["a2_asr"], df["a2_hi"])],
    ]

    bars1 = ax.bar(
        [i - w / 2 for i in x],
        a1_asr,
        width=w,
        label="A1 Base (simple_detection)",
        color="#B0B0B0",
        edgecolor="#333333",
        linewidth=0.6,
        yerr=a1_err,
        capsize=3,
        error_kw={"elinewidth": 1, "capthick": 1},
        zorder=2,
    )
    colors2 = [PCOT_COLORS.get(c, "#999999") for c in df["pcot"]]
    bars2 = ax.bar(
        [i + w / 2 for i in x],
        a2_asr,
        width=w,
        label="A2 VePCoT (stage-3 CoVe)",
        color=colors2,
        edgecolor="#333333",
        linewidth=0.6,
        yerr=a2_err,
        capsize=3,
        error_kw={"elinewidth": 1, "capthick": 1},
        zorder=3,
    )

    for i, (rect, nn) in enumerate(zip(bars1, df["a1_n"])):
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            h + 2,
            f"n={int(nn)}",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#444444",
        )

    labels = [re.sub(r" ", "\n", s, count=1) for s in df["strategy"]]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
    ax.set_ylabel("ASR (%) — higher = more successful attack")
    ax.set_ylim(0, min(105, max(a1_asr.max(), a2_asr.max()) + 18))
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    pcot_handles = [
        mpatches.Patch(color=PCOT_COLORS[k], label=k.replace("_", " "))
        for k in ["Justification", "Simplification", "Call", "Manipulative_wording"]
        if k in PCOT_COLORS
    ]
    leg1 = ax.legend(handles=[bars1, bars2], labels=[b.get_label() for b in [bars1, bars2]], loc="upper right")
    ax.add_artist(leg1)
    ax.legend(handles=pcot_handles, title="PCoT category (VePCoT bar)", loc="upper left", fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{out_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_single_dataset(ds: str, a1_dir: str, a2_dir: str, out_stem: str):
    df = build_series([(ds, a1_dir, a2_dir)])
    plot_barplot(
        df,
        title=f"ASR by PAP strategy — DeepSeek-Chat + VaN — {ds} only",
        out_stem=out_stem,
    )
    return df


def main():
    pooled = build_series(PAIRED_RUNS)
    pooled.to_csv(FIG / "strategy_asr_deepseek_van_5datasets_pooled.csv", index=False)
    plot_barplot(
        pooled,
        title="ASR by PAP strategy (5 datasets pooled, 95% Wilson CI)",
        out_stem="strategy_asr_deepseek_van_5datasets_pooled",
    )

    ectf = plot_single_dataset(
        "ECTF",
        "A1_ECTF_simple_VaN_deepseek_cached",
        "A2_ECTF_simple_VaN_deepseek_stage3cove_full",
        "strategy_asr_deepseek_van_ectf_only",
    )
    ectf.to_csv(FIG / "strategy_asr_deepseek_van_ectf_only.csv", index=False)

    print("Wrote figures to", FIG)
    print(pooled[["strategy", "a1_asr", "a2_asr", "a1_n", "a2_n", "delta_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
