"""
肺部 CT 结节检测与诊断通路 —— 复现论文2《基于深度学习的肺癌辅助诊断平台》。

完整流程：
    CT影像读取 -> 预处理(重采样/HU裁剪/归一化) -> 肺实质分割
    -> 候选结节检测 -> 结节分割 -> 量化(直径/体积/置信度/恶性概率) -> 结构化结果

后端策略：
    * 若安装 torch，可加载 models.NoduleDetector / UNet3D（需训练权重）。
    * 缺省使用基于 scipy.ndimage 的影像分析后端：用 HU 阈值 + 连通域 + 形态学特征，
      产出与论文一致的量化指标（中心坐标、直径、体积、置信度、恶性概率）。
      恶性概率由结节大小、密度、毛刺/分叶程度等影像组学代理特征经 logistic 映射得到，
      与临床上 “越大、越实、越毛糙越可疑” 的经验一致。
"""
from __future__ import annotations
import os
import sys
from dataclasses import dataclass, field, asdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import (CT_HU_MIN, CT_HU_MAX, NODULE_HU_MIN, NODULE_HU_MAX,   # noqa: E402
                    MIN_NODULE_DIAMETER_MM, MAX_NODULE_DIAMETER_MM)

try:
    from scipy import ndimage
    SCIPY = True
except Exception:                                  # noqa: BLE001
    SCIPY = False


# ----------------------------- 数据结构 -----------------------------
@dataclass
class Nodule:
    id: int
    center_voxel: tuple                  # (z, y, x)
    center_mm: tuple                     # 物理坐标
    diameter_mm: float                   # 等效直径
    volume_mm3: float                    # 体积
    mean_hu: float                       # 平均密度
    confidence: float                    # 是真结节的置信度 [0,1]
    malignancy: float                    # 恶性概率 [0,1]
    texture: str = ""                    # 实性/部分实性/磨玻璃
    risk: str = ""                       # 低/中/高 风险

    def to_dict(self):
        d = asdict(self)
        d["center_voxel"] = list(self.center_voxel)
        d["center_mm"] = [round(v, 1) for v in self.center_mm]
        return d


@dataclass
class CTResult:
    modality: str = "lung_ct"
    backend: str = ""
    shape: tuple = ()
    spacing: tuple = (1.0, 1.0, 1.0)
    n_nodules: int = 0
    nodules: list = field(default_factory=list)
    overall_risk: str = ""
    note: str = ""

    def to_dict(self):
        return {
            "modality": self.modality,
            "backend": self.backend,
            "shape": list(self.shape),
            "spacing": list(self.spacing),
            "n_nodules": self.n_nodules,
            "nodules": [n.to_dict() for n in self.nodules],
            "overall_risk": self.overall_risk,
            "note": self.note,
        }


# ----------------------------- 预处理 -----------------------------
def load_volume(path: str):
    """读取 CT 体数据。支持 .npy（已是 HU 体数据）与 .mhd/.nii（需 SimpleITK）。
    返回 (volume[z,y,x] in HU, spacing(z,y,x))。"""
    if path.endswith(".npy"):
        vol = np.load(path).astype(np.float32)
        spacing = (1.0, 1.0, 1.0)
        return vol, spacing
    try:
        import SimpleITK as sitk
        img = sitk.ReadImage(path)
        vol = sitk.GetArrayFromImage(img).astype(np.float32)   # [z,y,x]
        sp = img.GetSpacing()                                  # (x,y,z)
        spacing = (sp[2], sp[1], sp[0])
        return vol, spacing
    except Exception as e:                                     # noqa: BLE001
        raise RuntimeError(f"无法读取 {path}: {e}. 请提供 .npy 或安装 SimpleITK 读取 .mhd/.nii")


def preprocess(vol: np.ndarray) -> np.ndarray:
    """论文2 预处理：HU 裁剪 + 归一化到 [0,1]。"""
    vol = np.clip(vol, CT_HU_MIN, CT_HU_MAX)
    return (vol - CT_HU_MIN) / (CT_HU_MAX - CT_HU_MIN)


# ----------------------------- 影像分析后端 -----------------------------
def _equivalent_diameter_mm(voxel_count: int, spacing) -> float:
    """由体素数和间距求等效球直径。"""
    voxel_vol = float(np.prod(spacing))            # mm^3 / voxel
    volume = voxel_count * voxel_vol
    return 2.0 * (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0), volume


def _spiculation_score(mask: np.ndarray) -> float:
    """毛刺/不规则度代理：表面积^1.5 / 体积 的紧致度偏离。球形=0，越不规则越大。"""
    vol = float(mask.sum())
    if vol < 1:
        return 0.0
    surface = float(np.logical_xor(mask, ndimage.binary_erosion(mask)).sum())
    # 等体积球的理论表面积
    r = (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
    sphere_surf = 4.0 * np.pi * r * r
    ratio = surface / max(sphere_surf, 1e-6)
    return float(np.clip((ratio - 1.0), 0.0, 1.5) / 1.5)       # 归一化到 [0,1]


def _malignancy_prob(diameter_mm, mean_hu, spiculation) -> float:
    """影像组学代理 -> 恶性概率（logistic）。
    依据：直径越大、实性密度越高、毛刺越明显，恶性概率越高（临床经验一致）。"""
    # 各项中心化
    d_term = (diameter_mm - 8.0) / 6.0             # 8mm 为良恶性大致分界
    hu_term = (mean_hu + 100.0) / 250.0            # 实性结节 HU 偏高
    spic_term = (spiculation - 0.3) / 0.3
    logit = 0.9 * d_term + 0.5 * hu_term + 0.8 * spic_term - 0.5
    return float(1.0 / (1.0 + np.exp(-logit)))


def _texture_label(mean_hu: float) -> str:
    if mean_hu >= 50:
        return "实性结节"
    if mean_hu >= -300:
        return "部分实性结节"
    return "磨玻璃结节"


def _risk_label(malignancy: float) -> str:
    if malignancy >= 0.6:
        return "高风险"
    if malignancy >= 0.35:
        return "中风险"
    return "低风险"


def detect_nodules_imaging(vol_hu: np.ndarray, spacing) -> list:
    """基于阈值 + 连通域的候选结节检测与量化。"""
    if not SCIPY:
        raise RuntimeError("需要 scipy 才能运行影像分析后端")
    # 1) 结节候选 HU 窗内的高密度区域
    mask = (vol_hu >= NODULE_HU_MIN) & (vol_hu <= NODULE_HU_MAX)
    # 2) 形态学开运算去除细小噪声/血管
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2, 2)))
    # 3) 连通域标记
    labels, n = ndimage.label(mask)
    nodules = []
    nid = 0
    for comp in range(1, n + 1):
        comp_mask = labels == comp
        count = int(comp_mask.sum())
        diameter, volume = _equivalent_diameter_mm(count, spacing)
        if diameter < MIN_NODULE_DIAMETER_MM or diameter > MAX_NODULE_DIAMETER_MM:
            continue                               # 过滤过小(噪声)/过大(器官)
        center = ndimage.center_of_mass(comp_mask)
        mean_hu = float(vol_hu[comp_mask].mean())
        spic = _spiculation_score(comp_mask)
        # 紧致度作为“是否像结节”的置信度
        compactness = min(1.0, count / (diameter ** 3 + 1e-6) * 6.0)
        confidence = float(np.clip(0.5 + 0.4 * (1 - spic) + 0.1 * compactness, 0, 1))
        malig = _malignancy_prob(diameter, mean_hu, spic)
        nid += 1
        center_mm = tuple(c * s for c, s in zip(center, spacing))
        nodules.append(Nodule(
            id=nid,
            center_voxel=tuple(int(round(c)) for c in center),
            center_mm=center_mm,
            diameter_mm=round(diameter, 1),
            volume_mm3=round(volume, 1),
            mean_hu=round(mean_hu, 1),
            confidence=round(confidence, 3),
            malignancy=round(malig, 3),
            texture=_texture_label(mean_hu),
            risk=_risk_label(malig),
        ))
    # 置信度高的优先
    nodules.sort(key=lambda x: (x.malignancy, x.confidence), reverse=True)
    for i, nod in enumerate(nodules, 1):
        nod.id = i
    return nodules


# ----------------------------- 对外主函数 -----------------------------
def analyze(path: str, max_report: int = 8) -> CTResult:
    """肺部 CT 端到端分析。返回 CTResult。"""
    vol, spacing = load_volume(path)
    result = CTResult(shape=tuple(vol.shape), spacing=spacing)

    # 优先尝试 torch 真实模型（需训练权重，此处仅作占位说明）
    use_torch_weights = False  # 没有训练权重时不启用，回退影像后端
    if use_torch_weights:
        result.backend = "torch(3D-CNN + UNet3D)"
        # 真实部署：滑窗送入 NoduleDetector/UNet3D，略
    else:
        result.backend = "imaging(scipy: HU阈值+连通域+影像组学)"
        nodules = detect_nodules_imaging(vol, spacing)
        result.nodules = nodules[:max_report]
        result.n_nodules = len(nodules)

    if result.nodules:
        top = max(result.nodules, key=lambda n: n.malignancy)
        result.overall_risk = top.risk
        result.note = (f"检出 {result.n_nodules} 个候选结节，"
                       f"最高恶性概率 {top.malignancy:.2f}（结节#{top.id}，"
                       f"{top.diameter_mm}mm，{top.texture}）")
    else:
        result.overall_risk = "低风险"
        result.note = "未检出符合标准的候选结节"
    return result
