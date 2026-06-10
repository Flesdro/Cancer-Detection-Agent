"""
深度学习模型架构定义 —— 忠实复现两篇论文。

这些是真实可训练的 PyTorch 网络结构。若环境安装了 torch，pipeline 会优先加载它们；
否则 pipeline 自动回退到 core/pipelines 内的影像分析后端（仍能产出量化结果用于演示）。

包含：
  - DeepPT          : ResNet50 + 自编码器 + MLP（病理图像 -> 基因表达谱）   [论文1]
  - NoduleDetector  : 3D CNN 候选结节检测/分类                              [论文2 3D FastCNN]
  - UNet3D          : 3D U-Net 结节分割                                     [论文2]
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESNET_FEAT_DIM, AE_BOTTLENECK_DIM, N_GENES  # noqa: E402

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:                                  # noqa: BLE001
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    # ============================================================
    # 论文1：DeepPT —— 病理形态 -> 基因表达 的跨模态映射
    # 公式: Y = F_MLP( F_AE( F_ResNet(X) ) )
    # ============================================================
    class Autoencoder(nn.Module):
        """自编码器：把 2048 维 ResNet 特征压缩到 512 维瓶颈隐空间。
        训练阶段用重建损失(MSE)做无监督预训练；推理时只保留编码器。"""
        def __init__(self, in_dim=RESNET_FEAT_DIM, bottleneck=AE_BOTTLENECK_DIM):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, bottleneck), nn.ReLU(inplace=True))
            self.decoder = nn.Sequential(
                nn.Linear(bottleneck, in_dim))

        def forward(self, x):
            z = self.encoder(x)
            recon = self.decoder(z)
            return z, recon

    class DeepPT(nn.Module):
        """ResNet50(冻结/微调) + AE 编码器 + MLP 回归头。
        输出每个图块的基因表达预测，切片级结果对图块取均值。"""
        def __init__(self, n_genes=N_GENES, pretrained=True):
            super().__init__()
            from torchvision.models import resnet50, ResNet50_Weights
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = resnet50(weights=weights)
            backbone.fc = nn.Identity()            # 移除分类头, 输出 2048 维 GAP 特征
            self.backbone = backbone
            self.ae = Autoencoder()
            self.mlp = nn.Sequential(
                nn.Linear(AE_BOTTLENECK_DIM, AE_BOTTLENECK_DIM),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(AE_BOTTLENECK_DIM, n_genes))

        def forward(self, x):                      # x: [N_patches, 3, 224, 224]
            feat = self.backbone(x)                # [N, 2048]
            z, recon = self.ae(feat)               # [N, 512]
            tile_pred = self.mlp(z)                # [N, n_genes]
            slide_pred = tile_pred.mean(dim=0)     # 切片级表达谱
            return slide_pred, tile_pred, feat, recon

    # ============================================================
    # 论文2：3D 结节检测器（3D FastCNN 风格）
    # 输入预处理后的 3D patch，输出 结节置信度 + 良恶性概率
    # ============================================================
    class _Conv3dBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout),
                nn.ReLU(inplace=True),
                nn.Conv3d(cout, cout, 3, padding=1), nn.BatchNorm3d(cout),
                nn.ReLU(inplace=True), nn.MaxPool3d(2))

        def forward(self, x):
            return self.net(x)

    class NoduleDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                _Conv3dBlock(1, 16), _Conv3dBlock(16, 32), _Conv3dBlock(32, 64))
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                nn.Linear(64, 32), nn.ReLU(inplace=True))
            self.confidence = nn.Linear(32, 1)     # 是否为真结节
            self.malignancy = nn.Linear(32, 1)     # 良恶性概率

        def forward(self, x):                      # x: [B, 1, D, H, W]
            h = self.head(self.features(x))
            return torch.sigmoid(self.confidence(h)), torch.sigmoid(self.malignancy(h))

    # ============================================================
    # 论文2：3D U-Net 结节分割
    # ============================================================
    class UNet3D(nn.Module):
        def __init__(self, cin=1, cout=1, base=16):
            super().__init__()
            self.e1 = _Conv3dBlock(cin, base)
            self.e2 = _Conv3dBlock(base, base * 2)
            self.bottleneck = nn.Sequential(
                nn.Conv3d(base * 2, base * 4, 3, padding=1),
                nn.ReLU(inplace=True))
            self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
            self.d2 = nn.Conv3d(base * 4, base * 2, 3, padding=1)
            self.up1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
            self.d1 = nn.Conv3d(base * 2, base, 3, padding=1)
            self.out = nn.Conv3d(base, cout, 1)

        def forward(self, x):
            s1 = self.e1(x)
            s2 = self.e2(s1)
            b = self.bottleneck(s2)
            d2 = self.d2(torch.cat([self.up2(b), s2], 1))
            d1 = self.d1(torch.cat([self.up1(d2), s1], 1))
            return torch.sigmoid(self.out(d1))

else:
    # torch 不可用时的占位，便于 import 不报错
    DeepPT = Autoencoder = NoduleDetector = UNet3D = None
