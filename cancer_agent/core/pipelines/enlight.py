"""
ENLIGHT 用药反应评分 —— 复现论文1的无监督药物匹配算法。

核心思想（论文公式 3-9, 3-10）：
    对每个药物，预先构建其靶点的“合成致死(SL)”与“合成拯救(SR)”互作基因集；
    给定肿瘤基因表达谱 Y（已 z-score 标准化），按下式计算匹配分数 EMS：

        EMS = (1/M) * Σ_g [ α_g · I_SL(g) · y'_g  +  β_g · I_SR(g) · (1 - y'_g) ]

    再用 sigmoid 压到 [0,1]。EMS >= 0.54 判为潜在响应者。

这里内置一个小型药物面板（DRUG_PANEL），互作基因以索引模拟（演示用）。
真实部署时 SL/SR 基因集来自肿瘤细胞系依赖图谱 + 临床生存数据筛选。
"""
from __future__ import annotations
import numpy as np

# 药物面板：靶点 + 其 SL / SR 互作基因（用基因索引模拟，对应 5000 维表达谱）
DRUG_PANEL = {
    "ALK抑制剂(Crizotinib)":      {"target": "ALK",   "sl": range(0, 60),     "sr": range(60, 90)},
    "PARP抑制剂(Olaparib)":       {"target": "PARP1", "sl": range(100, 170),  "sr": range(170, 200)},
    "曲妥珠单抗(Trastuzumab)":     {"target": "ERBB2", "sl": range(200, 260),  "sr": range(260, 290)},
    "免疫检查点(Bintrafusp-α)":   {"target": "PD-L1", "sl": range(300, 360),  "sr": range(360, 390)},
    "EGFR-TKI(Gefitinib)":        {"target": "EGFR",  "sl": range(400, 460),  "sr": range(460, 490)},
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def score_drug(gene_profile: np.ndarray, sl, sr) -> float:
    """按论文公式计算单个药物的 EMS。gene_profile 已 z-score 标准化。"""
    # 把 z-score 压到 [0,1] 表示“相对活性”
    y = 1.0 / (1.0 + np.exp(-gene_profile))
    sl_idx = [i for i in sl if i < len(y)]
    sr_idx = [i for i in sr if i < len(y)]
    m = len(sl_idx) + len(sr_idx)
    if m == 0:
        return 0.5
    sl_term = float(np.sum(y[sl_idx]))               # SL 基因活性高 -> 易受药
    sr_term = float(np.sum(1.0 - y[sr_idx]))         # SR 基因活性低 -> 易受药
    raw = (sl_term + sr_term) / m                    # ∈ [0,1]
    # 居中后经 sigmoid，拉开区分度
    return _sigmoid((raw - 0.5) * 6.0)


def score_all_drugs(gene_profile: np.ndarray) -> dict:
    """对面板内所有药物计算 EMS。"""
    out = {}
    for name, info in DRUG_PANEL.items():
        ems = score_drug(gene_profile, info["sl"], info["sr"])
        out[name] = {"target": info["target"], "ems": ems}
    return out
