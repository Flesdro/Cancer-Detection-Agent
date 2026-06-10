"""
全局配置。

本项目复现并融合了两篇论文的算法流程：
  1. 《基于深度学习的肺癌辅助诊断平台》：CT 影像 -> 结节检测(3D CNN) -> 分割(3D U-Net) -> 良恶性量化
  2. 《基于深度学习的癌症治疗反应预测系统》：病理切片 -> DeepPT(ResNet50+AE+MLP) -> 基因表达谱 -> ENLIGHT 用药反应

设计原则：优雅降级。
  - 若安装了 torch / torchvision，使用真实深度模型（见 core/models.py）。
  - 否则使用基于 scipy/numpy/PIL 的、有医学依据的影像分析后端，保证现在就能运行演示。
"""
from __future__ import annotations
import os

# ---------- 肺部 CT 预处理参数（对应论文2 SimpleITK 预处理）----------
CT_TARGET_SPACING = (1.0, 1.0, 1.0)      # 重采样目标体素间距(mm)
CT_HU_MIN = -1000                        # HU 裁剪下界（空气）
CT_HU_MAX = 400                          # HU 裁剪上界（软组织/骨）
CT_LUNG_HU_MIN = -1000                   # 肺实质 HU 窗
CT_LUNG_HU_MAX = -400
NODULE_HU_MIN = -200                     # 结节候选 HU 窗（实性结节偏高密度）
NODULE_HU_MAX = 300
MIN_NODULE_DIAMETER_MM = 3.0             # 临床有意义结节最小直径
MAX_NODULE_DIAMETER_MM = 40.0

# ---------- 病理预处理参数（对应论文1 DeepPT 预处理）----------
PATCH_SIZE = 224                         # ResNet50 输入尺寸
WSI_TILE_SIZE = 512                      # WSI 下切块大小
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------- DeepPT 网络维度（对应论文1）----------
RESNET_FEAT_DIM = 2048                   # ResNet50 GAP 输出
AE_BOTTLENECK_DIM = 512                  # 自编码器瓶颈维度
N_GENES = 5000                           # MLP 预测的目标基因数

# ---------- ENLIGHT 用药反应参数（对应论文1）----------
EMS_THRESHOLD = 0.54                     # EMS>=0.54 判为潜在响应者

# ---------- Agent / LLM ----------
LLM_MODEL = "claude-sonnet-4-6"          # 协调大脑使用的模型
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# ---------- 路径 ----------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(PROJECT_ROOT, "sample_data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
