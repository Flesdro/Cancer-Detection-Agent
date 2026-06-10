"""
============================================================
 Kaggle 单文件版：LUNA16 结节真假分类器训练（3D CNN）
============================================================
对应论文2的 3D FastCNN —— 学习区分「真结节 vs 假阳性(血管/组织)」，
解决传统 baseline 假阳性高达每例上千的问题。

【为什么需要它】
  上一步传统方法在真实 CT 上 FP/scan 高达数百~数千。本脚本训练一个
  3D 卷积网络对每个候选做真假判别，把绝大多数假阳性剔除。

【操作】
  1) 右上 Settings → Accelerator → 选 GPU (T4 x2 或 P100)  ★必须开GPU★
  2) 确认已挂载 avc0706/luna16 数据集
  3) 新建 cell，粘贴本文件全部内容运行。

【输出】
  - 训练/验证每轮的 loss 与准确率
  - 验证集混淆矩阵、Sensitivity(真结节召回)、Specificity(假阳性剔除率)、AUC
  - 保存模型权重 nodule_classifier.pth
  这些指标就是你比赛报告里「深度学习 vs 传统方法」对比的核心数据。
"""
import os
import glob
import random

import numpy as np
import pandas as pd

# ----------------- 可调参数（先小后大）-----------------
MAX_CT     = 80      # 使用多少个 CT（None=全部445；先用80快速跑通）
PATCH      = 48      # 3D patch 边长（体素）
NEG_RATIO  = 4       # 负样本:正样本 比例（负样本极多，需下采样）
EPOCHS     = 12
BATCH      = 32
LR         = 1e-3
VAL_FRAC   = 0.2
SEED       = 42

random.seed(SEED); np.random.seed(SEED)


# ----------------- 1. 定位数据 -----------------
def locate():
    cts = [m for m in glob.glob("/kaggle/input/**/*.mhd", recursive=True)
           if "seg" not in m.lower()]
    cand = sorted(glob.glob("/kaggle/input/**/candidates_V2.csv", recursive=True), key=len)
    if not cand:
        cand = sorted(glob.glob("/kaggle/input/**/candidates*.csv", recursive=True), key=len)
    ct_map = {os.path.splitext(os.path.basename(m))[0]: m for m in cts}
    print(f"CT影像 {len(ct_map)} 个，候选文件: {cand[0]}")
    return ct_map, cand[0]


# ----------------- 2. 构建样本表（正样本全取，负样本下采样）-----------------
def build_sample_table(ct_map, cand_csv):
    df = pd.read_csv(cand_csv)
    df = df[df["seriesuid"].isin(ct_map)]                 # 只用本地有CT的候选
    series = list(df["seriesuid"].unique())
    random.shuffle(series)
    if MAX_CT:
        series = series[:MAX_CT]
    df = df[df["seriesuid"].isin(series)]

    pos = df[df["class"] == 1]
    neg = df[df["class"] == 0]
    n_neg = min(len(neg), len(pos) * NEG_RATIO)
    neg = neg.sample(n=n_neg, random_state=SEED)
    table = pd.concat([pos, neg]).reset_index(drop=True)

    # 按 series 划分 train/val，防止同一患者跨集泄漏
    n_val = max(1, int(len(series) * VAL_FRAC))
    val_series = set(series[:n_val])
    table["is_val"] = table["seriesuid"].isin(val_series)
    print(f"样本: 正 {len(pos)} / 负 {len(neg)}  |  "
          f"train series {len(series)-n_val} / val series {n_val}")
    return table, series


# ----------------- 3. 从 CT 裁 3D patch -----------------
def extract_patches(table, ct_map):
    import SimpleITK as sitk
    half = PATCH // 2
    X, y, val = [], [], []
    groups = table.groupby("seriesuid")
    for i, (suid, rows) in enumerate(groups):
        img = sitk.ReadImage(ct_map[suid])
        arr = sitk.GetArrayFromImage(img).astype(np.float32)   # [z,y,x]
        arr = np.clip(arr, -1000, 400)
        arr = (arr + 1000) / 1400.0                            # 归一化 [0,1]
        Z, Y, X_ = arr.shape
        for _, r in rows.iterrows():
            ix, iy, iz = img.TransformPhysicalPointToIndex(
                (float(r["coordX"]), float(r["coordY"]), float(r["coordZ"])))
            # 边界裁剪 + 居中 pad，保证输出固定 PATCH^3
            z0, y0, x0 = iz - half, iy - half, ix - half
            patch = np.zeros((PATCH, PATCH, PATCH), np.float32)
            sz, sy, sx = max(0, z0), max(0, y0), max(0, x0)
            ez, ey, ex = min(Z, z0 + PATCH), min(Y, y0 + PATCH), min(X_, x0 + PATCH)
            if ez <= sz or ey <= sy or ex <= sx:
                continue
            patch[sz-z0:ez-z0, sy-y0:ey-y0, sx-x0:ex-x0] = arr[sz:ez, sy:ey, sx:ex]
            X.append(patch[None])                              # 加通道维 -> [1,D,H,W]
            y.append(int(r["class"]))
            val.append(bool(r["is_val"]))
        if (i + 1) % 10 == 0:
            print(f"  已处理 {i+1}/{len(groups)} 例 CT，累计 patch {len(X)}")
    X = np.asarray(X, np.float16); y = np.asarray(y, np.int64); val = np.asarray(val)
    return X[~val], y[~val], X[val], y[val]


# ----------------- 4. 3D CNN（论文2 FastCNN 风格）-----------------
def build_model():
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(s, cin, cout):
            super().__init__()
            s.net = nn.Sequential(
                nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout),
                nn.ReLU(inplace=True), nn.MaxPool3d(2))
        def forward(s, x): return s.net(x)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(Block(1, 16), Block(16, 32), Block(32, 64))
            s.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                                   nn.Dropout(0.3), nn.Linear(64, 1))
        def forward(s, x): return s.head(s.f(x)).squeeze(1)
    return Net()


# ----------------- 5. 训练 + 评估 -----------------
def main():
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {dev}" + ("" if dev == "cuda" else "  ⚠ 没开GPU会很慢，建议Settings里开GPU"))

    ct_map, cand_csv = locate()
    table, _ = build_sample_table(ct_map, cand_csv)
    print("裁剪 3D patch 中（读取 mhd 较慢，请耐心）...")
    Xtr, ytr, Xva, yva = extract_patches(table, ct_map)
    print(f"train {len(ytr)}  val {len(yva)}  (正样本占比 "
          f"train {ytr.mean():.1%} / val {yva.mean():.1%})")

    tr = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                  torch.tensor(ytr, dtype=torch.float32)),
                    batch_size=BATCH, shuffle=True)
    va = DataLoader(TensorDataset(torch.tensor(Xva, dtype=torch.float32),
                                  torch.tensor(yva, dtype=torch.float32)),
                    batch_size=BATCH)

    model = build_model().to(dev)
    # 类别不平衡：给正样本更高权重
    pos_weight = torch.tensor([(ytr == 0).sum() / max(1, (ytr == 1).sum())]).to(dev)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    for ep in range(1, EPOCHS + 1):
        model.train(); tl = 0; tc = 0; tn = 0
        for xb, yb in tr:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            out = model(xb); loss = crit(out, yb)
            loss.backward(); opt.step()
            tl += loss.item() * len(yb)
            tc += ((out > 0).float() == yb).sum().item(); tn += len(yb)
        # 验证
        model.eval(); probs = []; gts = []
        with torch.no_grad():
            for xb, yb in va:
                p = torch.sigmoid(model(xb.to(dev))).cpu().numpy()
                probs += p.tolist(); gts += yb.numpy().tolist()
        probs = np.array(probs); gts = np.array(gts)
        vacc = ((probs > 0.5) == gts).mean()
        print(f"Epoch {ep:2d}  train_loss {tl/tn:.3f} acc {tc/tn:.3f}  |  val_acc {vacc:.3f}")

    # ---- 最终评估 ----
    pred = (probs > 0.5).astype(int)
    TP = int(((pred == 1) & (gts == 1)).sum()); FP = int(((pred == 1) & (gts == 0)).sum())
    TN = int(((pred == 0) & (gts == 0)).sum()); FN = int(((pred == 0) & (gts == 1)).sum())
    sens = TP / max(1, TP + FN); spec = TN / max(1, TN + FP)
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(gts, probs)
    except Exception:
        auc = float("nan")
    print("=" * 52)
    print("【验证集结果 —— 3D CNN 结节真假分类器】")
    print(f"  混淆矩阵:  TP={TP}  FP={FP}  TN={TN}  FN={FN}")
    print(f"  Sensitivity(真结节召回) : {sens:.1%}")
    print(f"  Specificity(假阳性剔除率): {spec:.1%}")
    print(f"  AUC                     : {auc:.3f}")
    print("-" * 52)
    print(f"对比意义：传统 baseline 几乎不剔除假阳性；本模型可剔除约 {spec:.0%} 的假阳性，")
    print(f"          同时保留 {sens:.0%} 的真结节。这就是深度学习相对传统方法的提升。")
    torch.save(model.state_dict(), "nodule_classifier.pth")
    print("模型已保存: nodule_classifier.pth")


if __name__ == "__main__":
    main()
