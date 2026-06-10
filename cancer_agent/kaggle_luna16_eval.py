"""
============================================================
 Kaggle 单文件版：LUNA16 结节检测 baseline 验证
============================================================
把本文件整个复制进 Kaggle Notebook 的一个 cell 即可运行，无需上传其它代码。

【操作三步】
  1) Kaggle 新建 Notebook，右侧 "Add Input" 搜索并挂载 LUNA16 数据集
     （推荐 kaggle.com/datasets/avc0706/luna16 或 eliasmarcon/luna-16）
  2) 第一个 cell 执行：  !pip install SimpleITK
  3) 第二个 cell 粘贴本文件全部内容并运行。

脚本会自动探查 /kaggle/input 下的 .mhd 与 annotations.csv，
对前 N 例 CT 跑“HU阈值+连通域+影像组学”检测，与真实标注匹配，
输出 baseline 指标：Sensitivity(检出率)、FP/scan、平均定位误差(mm)。

这条 baseline 故意用传统方法 —— 它的检出率/假阳性正是后续引入
3D U-Net 深度模型的对照基线。
"""
import os
import csv
import glob
from collections import defaultdict

import numpy as np
from scipy import ndimage

# ----------------- 可调参数 -----------------
MAX_SCANS = 20          # 评估前多少例（先小后大；设 None 跑全部）
HU_MIN, HU_MAX = -1000, 400
NODULE_HU_MIN, NODULE_HU_MAX = -200, 300
MIN_DIAM_MM, MAX_DIAM_MM = 3.0, 40.0


# ----------------- 自动探查数据路径 -----------------
def find_data():
    mhd = glob.glob("/kaggle/input/**/*.mhd", recursive=True)
    # 排除肺分割掩膜(seg-lungs)，只保留 CT 影像（掩膜与CT同名会污染检测）
    mhd = [m for m in mhd if "seg" not in m.lower()]
    # 标注可能有多份副本，选路径最短的主文件
    ann = sorted(glob.glob("/kaggle/input/**/annotations.csv", recursive=True), key=len)
    if not mhd:
        raise SystemExit("未找到 CT 的 .mhd —— 请确认已在右侧 Add Input 挂载 LUNA16 数据集")
    if not ann:
        raise SystemExit("未找到 annotations.csv —— 检查数据集是否包含标注文件")
    print(f"CT影像 {len(mhd)} 个（已排除seg掩膜），标注文件: {ann[0]}")
    return sorted(mhd), ann[0]


def load_annotations(path):
    """annotations.csv -> {seriesuid: [(x,y,z,diam_mm)]}（world坐标）"""
    ann = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ann[r["seriesuid"]].append((float(r["coordX"]), float(r["coordY"]),
                                        float(r["coordZ"]), float(r["diameter_mm"])))
    return ann


# ----------------- 检测后端（传统 baseline）-----------------
def detect(vol_hu, spacing_zyx):
    """HU阈值 + 形态学 + 连通域 -> 候选结节。返回 [(z,y,x,diam_mm)]。"""
    mask = (vol_hu >= NODULE_HU_MIN) & (vol_hu <= NODULE_HU_MAX)
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2, 2)))
    labels, n = ndimage.label(mask)
    voxel_vol = float(np.prod(spacing_zyx))
    out = []
    for c in range(1, n + 1):
        comp = labels == c
        cnt = int(comp.sum())
        volume = cnt * voxel_vol
        diam = 2.0 * (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)
        if diam < MIN_DIAM_MM or diam > MAX_DIAM_MM:
            continue
        z, y, x = ndimage.center_of_mass(comp)
        out.append((z, y, x, diam))
    return out


# ----------------- 匹配评估 -----------------
def world_to_voxel(w_xyz, origin, spacing):
    v = [(w - o) / s for w, o, s in zip(w_xyz, origin, spacing)]
    return (v[2], v[1], v[0])            # -> (z,y,x)


def match(preds, gts_vox, spacing_zyx):
    matched, errs, tp = set(), [], 0
    for (pz, py, px, _) in preds:
        best_j, best_d = -1, 1e9
        for j, (gz, gy, gx, gd) in enumerate(gts_vox):
            if j in matched:
                continue
            d = np.sqrt(((pz - gz) * spacing_zyx[0])**2 +
                        ((py - gy) * spacing_zyx[1])**2 +
                        ((px - gx) * spacing_zyx[2])**2)
            if d <= max(gd / 2.0, 3.0) and d < best_d:
                best_d, best_j = d, j
        if best_j >= 0:
            matched.add(best_j); errs.append(best_d); tp += 1
    return tp, errs


# ----------------- 主流程 -----------------
def main():
    import SimpleITK as sitk
    mhd_files, ann_path = find_data()
    ann = load_annotations(ann_path)

    files = [m for m in mhd_files
             if os.path.splitext(os.path.basename(m))[0] in ann]
    if MAX_SCANS:
        files = files[:MAX_SCANS]
    print(f"评估 {len(files)} 例\n" + "-" * 52)
    print(f"{'series':<26}{'GT':>4}{'TP':>4}{'FP':>4}  检出率")

    tot_gt = tot_tp = tot_fp = 0
    all_err = []
    for m in files:
        suid = os.path.splitext(os.path.basename(m))[0]
        img = sitk.ReadImage(m)
        vol = sitk.GetArrayFromImage(img).astype(np.float32)   # [z,y,x]
        vol = np.clip(vol, HU_MIN, HU_MAX)
        origin, spacing = img.GetOrigin(), img.GetSpacing()    # (x,y,z)
        spacing_zyx = (spacing[2], spacing[1], spacing[0])
        gts_vox = [(*world_to_voxel(g[:3], origin, spacing), g[3])
                   for g in ann[suid]]
        preds = detect(vol, spacing_zyx)
        tp, errs = match(preds, gts_vox, spacing_zyx)
        fp = len(preds) - tp
        tot_gt += len(gts_vox); tot_tp += tp; tot_fp += fp; all_err += errs
        print(f"{suid[:24]:<26}{len(gts_vox):>4}{tp:>4}{fp:>4}  "
              f"{tp/max(1,len(gts_vox)):.0%}")

    print("=" * 52)
    print("【Baseline 汇总（传统图像处理）】")
    print(f"  真实结节 : {tot_gt}   检出(TP): {tot_tp}   漏检(FN): {tot_gt-tot_tp}")
    print(f"  假阳性(FP): {tot_fp}")
    print(f"  Sensitivity : {tot_tp/max(1,tot_gt):.1%}")
    print(f"  FP / scan   : {tot_fp/max(1,len(files)):.2f}")
    if all_err:
        print(f"  平均定位误差: {np.mean(all_err):.2f} mm")
    print("-" * 52)
    print("提示：这是传统方法 baseline。检出率偏低/假阳性偏高属预期，")
    print("      正是后续 3D U-Net 深度模型要超越的对照基线。")


if __name__ == "__main__":
    main()
