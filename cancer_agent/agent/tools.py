"""
Agent 工具层：把诊断通路封装成 LLM 可调用的工具(function calling)。

每个工具有：
  - 一个 Python 实现（实际执行影像分析）
  - 一个符合 Anthropic tool-use 规范的 JSON schema（供 Claude 决定何时调用）
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.pipelines import lung_ct, pathology      # noqa: E402


# ----------------------------- 工具实现 -----------------------------
def run_lung_ct(image_path: str) -> dict:
    """分析肺部 CT，检测结节并评估恶性概率。"""
    if not os.path.exists(image_path):
        return {"error": f"文件不存在: {image_path}"}
    return lung_ct.analyze(image_path).to_dict()


def run_pathology(image_path: str) -> dict:
    """分析 H&E 病理图像，预测基因表达并评估用药反应。"""
    if not os.path.exists(image_path):
        return {"error": f"文件不存在: {image_path}"}
    return pathology.analyze(image_path).to_dict()


def detect_modality(image_path: str) -> dict:
    """根据文件类型/内容判断影像模态，决定走哪条通路。"""
    ext = os.path.splitext(image_path)[1].lower()
    if ext in (".npy", ".mhd", ".nii", ".gz", ".dcm"):
        return {"modality": "lung_ct", "reason": "三维医学影像格式，走肺部CT结节检测通路"}
    if ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        return {"modality": "pathology", "reason": "二维切片图像，走病理→基因→用药反应通路"}
    return {"modality": "unknown", "reason": f"未识别的扩展名 {ext}"}


# 工具名 -> 实现 的映射
TOOL_IMPL = {
    "detect_modality": detect_modality,
    "run_lung_ct": run_lung_ct,
    "run_pathology": run_pathology,
}


# ----------------------------- 工具 schema（供 Claude function-calling）-----------------------------
TOOL_SCHEMAS = [
    {
        "name": "detect_modality",
        "description": "根据影像文件路径判断它是肺部CT(三维)还是病理切片(二维)，用于决定调用哪条诊断通路。",
        "input_schema": {
            "type": "object",
            "properties": {"image_path": {"type": "string", "description": "影像文件的绝对路径"}},
            "required": ["image_path"],
        },
    },
    {
        "name": "run_lung_ct",
        "description": ("分析肺部CT影像：预处理后检测肺结节，输出每个结节的中心坐标、等效直径(mm)、"
                        "体积、平均HU密度、置信度、恶性概率与风险等级。用于肺癌早期筛查与良恶性判断。"),
        "input_schema": {
            "type": "object",
            "properties": {"image_path": {"type": "string", "description": "CT体数据路径(.npy/.mhd/.nii)"}},
            "required": ["image_path"],
        },
    },
    {
        "name": "run_pathology",
        "description": ("分析H&E病理切片：经DeepPT通路预测基因表达谱，再由ENLIGHT计算各候选抗癌药的"
                        "匹配分数EMS，输出潜在响应药物与肿瘤区域占比。用于分子分型与个体化用药参考。"),
        "input_schema": {
            "type": "object",
            "properties": {"image_path": {"type": "string", "description": "病理图像路径(.png/.jpg/.tif)"}},
            "required": ["image_path"],
        },
    },
]
