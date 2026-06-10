"""
生成合成演示数据：一段含人工结节的肺部 CT 体数据(.npy) 与一张合成 H&E 病理图(.png)。
仅用于让 Agent 在没有真实医学数据时也能跑通端到端流程。
"""
from __future__ import annotations
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def make_ct(path: str, shape=(64, 128, 128), seed=0):
    """造一段 HU 体数据：肺实质背景(-800HU左右) + 几个实性球形结节。"""
    rng = np.random.default_rng(seed)
    vol = np.full(shape, -820.0, dtype=np.float32)         # 肺实质
    vol += rng.normal(0, 30, shape)                        # 噪声
    # 胸壁/纵隔高密度边框
    vol[:, :8, :] = 50; vol[:, -8:, :] = 50
    vol[:, :, :8] = 50; vol[:, :, -8:] = 50

    nodules = [  # (z,y,x, 半径voxel, 中心HU) —— 不同大小/密度，覆盖良恶性谱
        (30, 50, 60, 9, 60),     # 大、实性 -> 偏恶性
        (40, 80, 40, 4, -30),    # 小、部分实性 -> 中低风险
        (20, 40, 90, 6, 30),     # 中等实性 -> 中风险
    ]
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    for z, y, x, rad, hu in nodules:
        d2 = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2
        ball = d2 <= rad ** 2
        # 加一点毛刺：随机外延
        spic = (d2 <= (rad + 2) ** 2) & (rng.random(shape) > 0.6)
        vol[ball] = hu + rng.normal(0, 10, ball.sum())
        vol[spic] = hu - 50
    np.save(path, vol)
    return path


def make_pathology(path: str, size=512, seed=1):
    """造一张 H&E 风格病理图：粉色胞质背景 + 蓝紫色细胞核团簇(高密度=肿瘤区)。"""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[..., 0] = 225; img[..., 1] = 180; img[..., 2] = 205   # 伊红粉底
    img += rng.integers(-12, 12, img.shape, dtype=np.int16).astype(np.uint8)
    # 撒细胞核（蓝紫色点），右上区域更密集（肿瘤巢）
    n_nuclei = 4000
    for _ in range(n_nuclei):
        if rng.random() < 0.6:
            cy, cx = rng.integers(0, size // 2), rng.integers(size // 2, size)
        else:
            cy, cx = rng.integers(0, size), rng.integers(0, size)
        r = rng.integers(2, 5)
        y0, y1 = max(0, cy - r), min(size, cy + r)
        x0, x1 = max(0, cx - r), min(size, cx + r)
        img[y0:y1, x0:x1] = [90, 40, 120]                     # 苏木精核
    Image.fromarray(img).save(path)
    return path


if __name__ == "__main__":
    ct = make_ct(os.path.join(HERE, "demo_ct.npy"))
    pa = make_pathology(os.path.join(HERE, "demo_pathology.png"))
    print("已生成:", ct)
    print("已生成:", pa)
