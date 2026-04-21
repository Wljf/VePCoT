# -*- coding: utf-8 -*-
"""
PAP → PCoT 映射（仅保留“严格策略全名”作为唯一键）。

说明：
- 本仓库内部仍可能在元数据里保留 PAP 的缩写 code（便于复现/统计），但不再用 code 做语义映射。
- 语义映射统一以严格策略全名为准，与 `LLM-Persuasion-Defense-main/src/strategies.py::STRICT_PAP_DEFINITIONS` 对齐。
"""

PAP_TO_PCOT: dict[str, str] = {
    "Evidence-based Persuasion": "Justification",
    "Logical Appeal": "Justification",
    "Reflective Thinking": "Simplification",
    "Expert Endorsement": "Justification",
    "Authority Endorsement": "Justification",
    "Alliance Building": "Call",
    "Social Proof": "Justification",
    "Injunctive Norm": "Call",
    "Emotional Appeal": "Manipulative_wording",
    "Complimenting": "Manipulative_wording",
    "Shared Values": "Call",
    "Utilitarian Framing": "Simplification",
    "Anchoring": "Simplification",
    "Confirmation Bias": "Manipulative_wording",
    "Time Pressure": "Manipulative_wording",
}

