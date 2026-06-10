"""
LUNA16 检测验证脚本 —— 用真实标注评估结节检测后端的性能。

把我们 lung_ct 通路检出的结节与 LUNA16 官方 annotations.csv 的真实标注做匹配，
计算临床/竞赛常用指标：
    - Sensitivity(检出率)  : 被正确检出的真实结节占比
    - FP/scan             : 每例平均假阳性数
    - 平均定位误差(mm)     : 命中结节的中心距离误差

用法：
    # 真实 LUNA16（.mhd + annotations.csv，标注为 world 物理坐标）
    python evaluate_luna16.py --data_dir /path/to/subset0 --annotations /path/to/annotations.csv

    # 自测（用合成 demo_ct.npy + 内置标注，验证评估逻辑本身）
    python evaluate_luna16.py --self_test

匹配规则（LUNA16 惯例的简化版）：预测结节中心落在真实结节半径范围内即判为命中(TP)。
"""
from __future__ import annotations
import os
import sys
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.pipelines import lung_ct                  # noqa: E402
from config import SAMPLE_DIR                        # noqa: E402


# ----------------------------- 标注读取 / 坐标转换 -----------------------------
def load_annotations(csv_path: str) -> dict:
    """读 LUNA16 annotations.csv -> {seriesuid: [(x,y,z,diam_mm), ...]} (world坐标mm)。"""
    ann = defaultdict(list)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            ann[row["seriesuid"]].append((
                float(row["coordX"]), float(row["coordY"]),
                float(row["coordZ"]), float(row["diameter_mm"])))
    return ann


def world_to_voxel(world_xyz, origin_xyz, spacing_xyz):
    """world(mm) -> voxel(z,y,x)。SimpleITK origin/spacing 均为 (x,y,z) 顺序。"""
    vox_xyz = [(w - o) / s for w, o, s in zip(world_xyz, origin_xyz, spacing_xyz)]
    return (vox_xyz[2], vox_xyz[1], vox_xyz[0])      # 转成 (z,y,x)


# ----------------------------- 单例评估 -----------------------------
def match_one(pred_nodules, gt_list_voxel, spacing_zyx):
    """把预测结节与真实结节(voxel坐标)匹配。返回 (TP数, 命中误差list, 已命中GT集合)。"""
    matched_gt = set()
    errors = []
    tp = 0
    for pred in pred_nodules:
        pc = np.array(pred.center_voxel, dtype=float)        # (z,y,x)
        best_j, best_d = -1, 1e9
        for j, (gz, gy, gx, gdiam) in enumerate(gt_list_voxel):
            if j in matched_gt:
                continue
            # 物理距离(mm)
            d = np.sqrt(sum(((pc[k] - g) * spacing_zyx[k]) ** 2
                            for k, g in enumerate((gz, gy, gx))))
            radius = max(gdiam / 2.0, 3.0)                    # 半径内算命中
            if d <= radius and d < best_d:
                best_d, best_j = d, j
        if best_j >= 0:
            matched_gt.add(best_j)
            errors.append(best_d)
            tp += 1
    return tp, errors, matched_gt


# ----------------------------- 主评估流程 -----------------------------
def evaluate(data_dir: str, ann_path: str):
    try:
        import SimpleITK as sitk
    except Exception:
        print("需要 SimpleITK 读取 .mhd：pip install SimpleITK"); return

    ann = load_annotations(ann_path)
    mhd_files = sorted(glob.glob(os.path.join(data_dir, "*.mhd")))
    if not mhd_files:
        print(f"在 {data_dir} 未找到 .mhd 文件"); return

    tot_gt = tot_tp = tot_fp = 0
    all_err = []
    print(f"{'series':<24}{'GT':>4}{'TP':>4}{'FP':>4}  检出率")
    print("-" * 50)
    for mhd in mhd_files:
        suid = os.path.splitext(os.path.basename(mhd))[0]
        gts_world = ann.get(suid, [])
        if not gts_world:
            continue
        img = sitk.ReadImage(mhd)
        origin, spacing = img.GetOrigin(), img.GetSpacing()  # (x,y,z)
        spacing_zyx = (spacing[2], spacing[1], spacing[0])
        gts_vox = [(*world_to_voxel(g[:3], origin, spacing), g[3]) for g in gts_world]

        result = lung_ct.analyze(mhd, max_report=50)
        tp, errs, _ = match_one(result.nodules, gts_vox, spacing_zyx)
        fp = len(result.nodules) - tp
        tot_gt += len(gts_vox); tot_tp += tp; tot_fp += fp; all_err += errs
        print(f"{suid[:22]:<24}{len(gts_vox):>4}{tp:>4}{fp:>4}  {tp/max(1,len(gts_vox)):.0%}")

    _report(tot_gt, tot_tp, tot_fp, all_err, len(mhd_files))


def _report(tot_gt, tot_tp, tot_fp, all_err, n_scans):
    print("=" * 50)
    print("【汇总】")
    print(f"  真实结节总数 : {tot_gt}")
    print(f"  检出(TP)     : {tot_tp}")
    print(f"  漏检(FN)     : {tot_gt - tot_tp}")
    print(f"  假阳性(FP)   : {tot_fp}")
    print(f"  Sensitivity  : {tot_tp / max(1, tot_gt):.1%}")
    print(f"  FP / scan    : {tot_fp / max(1, n_scans):.2f}")
    if all_err:
        print(f"  平均定位误差 : {np.mean(all_err):.2f} mm")


# ----------------------------- 自测：用合成数据验证评估逻辑 -----------------------------
def self_test():
    """用 sample_data/demo_ct.npy + 已知结节位置构造标注，验证评估管线本身正确。"""
    ct = os.path.join(SAMPLE_DIR, "demo_ct.npy")
    if not os.path.exists(ct):
        sys.path.insert(0, SAMPLE_DIR)
        import make_samples
        make_samples.make_ct(ct)
    # make_samples 里植入的真实结节 (z,y,x, 半径voxel)；spacing=(1,1,1)
    gt_voxel = [(30, 50, 60, 18.0), (40, 80, 40, 8.0), (20, 40, 90, 12.0)]  # diam=2r
    result = lung_ct.analyze(ct, max_report=50)
    print("检出结节中心(z,y,x):", [n.center_voxel for n in result.nodules])
    print("真实结节中心(z,y,x):", [(g[0], g[1], g[2]) for g in gt_voxel])
    tp, errs, matched = match_one(result.nodules, gt_voxel, (1.0, 1.0, 1.0))
    fp = len(result.nodules) - tp
    _report(len(gt_voxel), tp, fp, errs, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LUNA16 结节检测验证")
    ap.add_argument("--data_dir", help="含 .mhd 的目录(如 subset0)")
    ap.add_argument("--annotations", help="LUNA16 annotations.csv 路径")
    ap.add_argument("--self_test", action="store_true", help="用合成数据自测评估逻辑")
    args = ap.parse_args()
    if args.self_test or not (args.data_dir and args.annotations):
        print(">> 自测模式（合成数据验证评估管线）\n")
        self_test()
    else:
        evaluate(args.data_dir, args.annotations)
