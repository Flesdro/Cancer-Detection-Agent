"""
诊断服务层：复用 core/ 的算法通路，封装为后端可调用的业务逻辑。

职责：
  - 读取影像 -> 识别模态 -> 调度对应通路 -> 结构化结果
  - 生成「Agent 看到的影像」预览（CT 肺窗切片自动圈注结节 / 病理缩略图）
  - 生成 Agent 推理步骤（供前端动画）
算法本身（结节检测、DeepPT、ENLIGHT）原样复用，不在此重复实现。
"""
from __future__ import annotations
import os
import io
import sys
import base64

import numpy as np
from PIL import Image, ImageDraw

# 把 cancer_agent 根目录加入 path，复用既有算法模块
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import (SAMPLE_DIR, CT_LUNG_HU_MIN, CT_LUNG_HU_MAX,      # noqa: E402
                    EMS_THRESHOLD)
from agent.tools import TOOL_IMPL, detect_modality                  # noqa: E402
from agent.orchestrator import (render_lung_report,                 # noqa: E402
                                render_pathology_report)

EXT_CT = (".npy", ".mhd", ".nii", ".gz", ".dcm")
EXT_PATH = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
SUPPORTED_EXT = EXT_CT + EXT_PATH


# ----------------------------- 样本 -----------------------------
SAMPLES = {
    "ct": {
        "id": "ct", "title": "肺部 CT（含人工结节）", "modality": "lung_ct",
        "desc": "64×128×128 体数据，预置 3 个不同大小/密度结节，覆盖良恶性谱。",
    },
    "pathology": {
        "id": "pathology", "title": "H&E 病理切片", "modality": "pathology",
        "desc": "512×512 合成切片，右上为高核密度肿瘤巢，驱动基因表达→用药预测。",
    },
}


def ensure_samples() -> dict:
    ct = os.path.join(SAMPLE_DIR, "demo_ct.npy")
    pa = os.path.join(SAMPLE_DIR, "demo_pathology.png")
    if not (os.path.exists(ct) and os.path.exists(pa)):
        sys.path.insert(0, SAMPLE_DIR)
        import make_samples
        make_samples.make_ct(ct)
        make_samples.make_pathology(pa)
    return {"ct": ct, "pathology": pa}


# ----------------------------- 预览 -----------------------------
def _to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ct_preview(path: str, result: dict, max_w: int = 420):
    vol = np.load(path).astype(np.float32)
    nodules = result.get("nodules", [])
    z = int(nodules[0]["center_voxel"][0]) if nodules else vol.shape[0] // 2
    z = max(0, min(vol.shape[0] - 1, z))
    g = np.clip((vol[z] - CT_LUNG_HU_MIN) / (CT_LUNG_HU_MAX - CT_LUNG_HU_MIN), 0, 1)
    img = Image.fromarray((g * 255).astype(np.uint8)).convert("RGB")
    scale = max(1, max_w // img.width)
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    for n in nodules:
        zc, yc, xc = n["center_voxel"]
        if abs(int(zc) - z) > 6:
            continue
        cy, cx = yc * scale, xc * scale
        r = max(8, n["diameter_mm"] * scale * 0.7)
        color = (255, 70, 70) if n["malignancy"] >= 0.6 else (
            (255, 190, 60) if n["malignancy"] >= 0.35 else (90, 220, 130))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=3)
        draw.text((cx - r, cy - r - 12), f"#{n['id']}", fill=color)
    return _to_b64_png(img), z


def path_preview(path: str, max_w: int = 420) -> str:
    img = Image.open(path).convert("RGB")
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)), Image.LANCZOS)
    return _to_b64_png(img)


# ----------------------------- 推理步骤 -----------------------------
def _lung_steps(r: dict) -> list:
    return [
        {"k": "detect_modality", "label": "识别影像模态", "detail": "三维 .npy 体数据 → 肺部 CT 通路"},
        {"k": "preprocess", "label": "预处理", "detail": f"HU 裁剪 + 归一化，体数据 {r['shape']}"},
        {"k": "segment", "label": "肺实质分割 + 结节候选检测", "detail": "HU 阈值 + 形态学开运算 + 连通域标记"},
        {"k": "quantify", "label": "结节量化", "detail": f"等效直径 / 体积 / 密度 / 影像组学 → 检出 {r['n_nodules']} 个候选"},
        {"k": "malignancy", "label": "良恶性评估", "detail": f"logistic 影像组学映射 → 整体风险「{r['overall_risk']}」"},
        {"k": "report", "label": "撰写结构化诊断报告", "detail": "影像所见 / 量化指标 / 风险分层 / 随访建议"},
    ]


def _path_steps(r: dict) -> list:
    rec = "、".join(r["recommended"]) or "无明确匹配"
    return [
        {"k": "detect_modality", "label": "识别影像模态", "detail": "二维 H&E 图像 → 病理通路"},
        {"k": "tiling", "label": "分块采样 + 染色归一化", "detail": f"Sobel 过滤背景，采样 {r['n_patches']} 个组织图块"},
        {"k": "deeppt", "label": "DeepPT 预测基因表达", "detail": "ResNet50 → 自编码器512维 → MLP → 5000 维表达谱"},
        {"k": "pathways", "label": "通路活性解读", "detail": "增殖 / 免疫浸润 / DNA修复缺陷 / HER2 样表型"},
        {"k": "enlight", "label": "ENLIGHT 用药匹配评分", "detail": f"逐药计算 EMS（阈值 {EMS_THRESHOLD}）"},
        {"k": "report", "label": "撰写用药/分型报告", "detail": f"推荐优先评估：{rec}"},
    ]


# ----------------------------- 诊断主逻辑 -----------------------------
class DiagnosisError(Exception):
    """业务层可预期错误（如不支持的文件类型），路由层转 400。"""


def run_diagnose(image_path: str, question: str = "") -> dict:
    modality = detect_modality(image_path)["modality"]
    if modality == "lung_ct":
        result = TOOL_IMPL["run_lung_ct"](image_path)
        if "error" in result:
            raise DiagnosisError(result["error"])
        preview, z = ct_preview(image_path, result)
        return {
            "modality": "lung_ct",
            "modality_label": "肺部 CT · 结节检测与良恶性评估",
            "paper": "论文2《基于深度学习的肺癌辅助诊断平台》",
            "result": result, "preview": preview, "preview_slice": z,
            "steps": _lung_steps(result), "report": render_lung_report(result, question),
        }
    if modality == "pathology":
        result = TOOL_IMPL["run_pathology"](image_path)
        if "error" in result:
            raise DiagnosisError(result["error"])
        return {
            "modality": "pathology",
            "modality_label": "H&E 病理 · 基因表达与个体化用药",
            "paper": "论文1《基于深度学习的癌症治疗反应预测系统》",
            "result": result, "preview": path_preview(image_path), "preview_slice": None,
            "steps": _path_steps(result), "report": render_pathology_report(result, question),
        }
    ext = os.path.splitext(image_path)[1]
    raise DiagnosisError(f"无法识别影像模态（扩展名 {ext}）。请上传 CT(.npy) 或病理图(.png/.jpg)。")
