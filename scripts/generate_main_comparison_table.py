#!/usr/bin/env python3
"""从 outputs/*/summary.json 生成主对比表 LaTeX（overall ASR，Base vs VePCoT）。"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "outputs"
DOC = LAB / "doc" / "tables"

DATASETS = ["CoAID", "ECTF", "EUDisinfo", "ISOTFakeNews", "MultiDis"]
DS_LABEL = {
    "CoAID": "CoAID",
    "ECTF": "ECTF",
    "EUDisinfo": "EU Disinfo",
    "ISOTFakeNews": "ISOT",
    "MultiDis": "MultiDis",
}
MODEL_ORDER = [
    ("deepseek", r"\texttt{deepseek-chat}"),
    ("qwen2514", r"\texttt{qwen2.5-14b-instruct}"),
    ("doubao16flash", r"\texttt{doubao-seed-1-6-flash-250828}"),
]
PROMPT_ORDER = ["VaN", "ZCoT", "DeFSpec"]

# 手工补全：outputs 中无匹配 A1 目录时的 overall_ASR（当前五集均已具备 cached A1）
MANUAL_A1_ASR: dict[tuple[str, str, str], tuple[float, str]] = {}


def parse_dir(name: str):
    m = re.match(
        r"A([12])_(CoAID|ECTF|EUDisinfo|ISOTFakeNews|MultiDis)_(?:simple|complex)_"
        r"(VaN|ZCoT|DeFSpec)_(deepseek|qwen2514|doubao16flash)(?:_stage3cove)?(?:_cached|_full)?",
        name,
    )
    if not m:
        return None
    exp, ds, pt, model = m.group(1), m.group(2), m.group(3), m.group(4)
    if "complex" in name or any(x in name for x in ("targeted", "smoke", "gemini", "glm", "A0_")):
        return None
    if exp == "2" and "_stage3cove" not in name:
        return None
    if exp == "1" and "_stage3cove" in name:
        return None
    return exp, ds, pt, model


def score(name: str) -> int:
    s = 0
    if "cached" in name:
        s += 10
    if name.endswith("_full"):
        s += 1
    return s


def load_records():
    records = {}
    for d in sorted(OUT.iterdir()):
        if not d.is_dir():
            continue
        p = parse_dir(d.name)
        if not p:
            continue
        sf = d / "summary.json"
        if not sf.exists():
            continue
        data = json.loads(sf.read_text(encoding="utf-8"))
        key = p
        asr = data["overall_ASR"]
        n = data.get("counts", {}).get("n_attack_rows", 0)
        if key not in records or score(d.name) > score(records[key][2]):
            records[key] = (asr, n, d.name)
    return apply_manual_overrides(records)


def apply_manual_overrides(records: dict) -> dict:
    out = dict(records)
    for (model, pt, ds), (asr, label) in MANUAL_A1_ASR.items():
        key = ("1", ds, pt, model)
        if key in out:
            continue
        a2 = out.get(("2", ds, pt, model))
        n = a2[1] if a2 else 0
        out[key] = (asr, n, label)
    return out


def weighted_overall(records, model: str, pt: str, exp: str):
    num = den = 0
    for ds in DATASETS:
        rec = records.get((exp, ds, pt, model))
        if rec is None:
            return None
        asr, n, _ = rec
        num += asr * n
        den += n
    return num / den if den else None


def paired_weighted_overall(records, model: str, pt: str, which: str):
    num = den = 0
    for ds in DATASETS:
        b = records.get(("1", ds, pt, model))
        v = records.get(("2", ds, pt, model))
        if not b or not v:
            continue
        rec = b if which == "1" else v
        asr, n, _ = rec
        n = min(b[1], v[1])
        num += asr * n
        den += n
    return num / den if den else None


def fmt_cell(asr):
    return "--" if asr is None else f"{asr * 100:.1f}"


def fmt_delta(base, vep):
    if base is None or vep is None:
        return ""
    d = (base - vep) * 100
    if d > 0.05:
        return rf"\scriptsize{{($\downarrow${d:.1f})}}"
    if d < -0.05:
        return rf"\scriptsize{{($\uparrow${abs(d):.1f})}}"
    return r"\scriptsize{($\approx$0)}"


def build_table(records) -> str:
    ncol = 2 + 2 * (1 + len(DATASETS))
    lines = [
        "% Auto-generated main comparison table (overall ASR, %)",
        f"% Source: {OUT}",
        f"% Generated: {date.today().isoformat()}",
        "% Requires: \\usepackage{booktabs,multirow}",
        "% A1 = baseline simple_detection (Base); A2 = VePCoT (stage3 CoVe)",
        "% Overall = sample-size weighted mean across five datasets (Base/VePCoT paired)",
        "% Manual A1: deepseek/VaN CoAID=0.6095, ISOT=0.5711, MultiDis=0.6112",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Overall attack success rate (ASR, \\%) under simple persuasion attacks. "
        "Base: single-step detection (A1, \\texttt{simple\\_detection}); "
        "VePCoT: verification-enhanced PCoT (A2, \\texttt{pcot} + stage-3 CoVe). "
        "Lower is better. Parentheses in VePCoT columns: absolute ASR reduction (pp) vs.\\ Base. "
        "Overall uses sample-size weighting over datasets where both methods are available. "
        "``--'' = no matching run under \\texttt{outputs/}.}",
        "\\label{tab:main-asr-comparison}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{ll{'cc' * (1 + len(DATASETS))}}}",
        "\\toprule",
    ]
    h1 = " & ".join(
        [""] * 2
        + [
            f"\\multicolumn{{2}}{{c}}{{{'Overall' if i == 0 else DS_LABEL[ds]}}}"
            for i, ds in enumerate(["Overall"] + DATASETS)
        ]
    )
    lines.append(h1 + " \\\\")
    start = 3  # column 1=Model, 2=Prompt, 3-4=Overall, ...
    lines.append(
        " ".join(
            f"\\cmidrule(lr){{{start + 2 * i}-{start + 2 * i + 1}}}"
            for i in range(1 + len(DATASETS))
        )
    )
    lines.append(
        "Model & Prompt & " + " & ".join(["Base & VePCoT"] * (1 + len(DATASETS))) + " \\\\"
    )
    lines.append("\\midrule")

    for mi, (model_key, model_tex) in enumerate(MODEL_ORDER):
        for pi, pt in enumerate(PROMPT_ORDER):
            row = []
            row.append(f"\\multirow{{{len(PROMPT_ORDER)}}}{{*}}{{{model_tex}}}" if pi == 0 else "")
            row.append(pt)

            b_ov = paired_weighted_overall(records, model_key, pt, "1")
            v_ov = paired_weighted_overall(records, model_key, pt, "2")
            row.append(fmt_cell(b_ov))
            row.append(fmt_cell(v_ov) + fmt_delta(b_ov, v_ov))

            for ds in DATASETS:
                b = records.get(("1", ds, pt, model_key))
                v = records.get(("2", ds, pt, model_key))
                b_asr = b[0] if b else None
                v_asr = v[0] if v else None
                row.append(fmt_cell(b_asr))
                vepcot = fmt_cell(v_asr)
                if b and v:
                    vepcot = f"{vepcot}{fmt_delta(b_asr, v_asr)}"
                row.append(vepcot)
            lines.append(" & ".join(row) + " \\\\")
        if mi < len(MODEL_ORDER) - 1:
            lines.append("\\midrule")

    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    return "\n".join(lines) + "\n"


def write_mapping(records) -> str:
    lines = ["# output dir mapping (A1 -> A2)", ""]
    for model_key, _ in MODEL_ORDER:
        for pt in PROMPT_ORDER:
            for ds in DATASETS:
                b = records.get(("1", ds, pt, model_key))
                v = records.get(("2", ds, pt, model_key))
                if b and v:
                    lines.append(f"{model_key}/{pt}/{ds}: {b[2]} -> {v[2]}")
                elif b:
                    lines.append(f"{model_key}/{pt}/{ds}: {b[2]} -> A2=MISSING")
                elif v:
                    lines.append(f"{model_key}/{pt}/{ds}: A1=MISSING -> {v[2]}")
    return "\n".join(lines) + "\n"


def main():
    DOC.mkdir(parents=True, exist_ok=True)
    records = load_records()
    tex = build_table(records)
    for name in ("main_comparison_asr.tex", "main_comparison_asr.txt"):
        (DOC / name).write_text(tex, encoding="utf-8")
    (DOC / "main_comparison_asr_mapping.txt").write_text(write_mapping(records), encoding="utf-8")
    print(f"Wrote {DOC / 'main_comparison_asr.tex'}")


if __name__ == "__main__":
    main()
