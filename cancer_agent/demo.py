"""
癌症识别 + 诊断 Agent —— 命令行入口 / 端到端演示。

用法：
    # 1) 一键演示（自动生成合成数据并跑两条通路）
    python demo.py

    # 2) 诊断指定影像
    python demo.py --image /path/to/ct.npy
    python demo.py --image /path/to/slide.png --question "该患者是否适合PARP抑制剂?"

若设置环境变量 ANTHROPIC_API_KEY，Agent 会用 Claude 做工具调度与报告撰写；
否则使用本地确定性模式，保证离线可演示。
"""
from __future__ import annotations
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.orchestrator import diagnose             # noqa: E402
from config import SAMPLE_DIR, ANTHROPIC_API_KEY    # noqa: E402


def ensure_samples():
    ct = os.path.join(SAMPLE_DIR, "demo_ct.npy")
    pa = os.path.join(SAMPLE_DIR, "demo_pathology.png")
    if not (os.path.exists(ct) and os.path.exists(pa)):
        sys.path.insert(0, SAMPLE_DIR)
        import make_samples
        make_samples.make_ct(ct)
        make_samples.make_pathology(pa)
    return ct, pa


def main():
    ap = argparse.ArgumentParser(description="癌症识别+诊断 Agent")
    ap.add_argument("--image", help="影像文件路径(.npy/.mhd CT 或 .png/.jpg 病理)")
    ap.add_argument("--question", default="", help="给医生的附加问题(可选)")
    args = ap.parse_args()

    mode = "LLM(Claude)" if ANTHROPIC_API_KEY else "本地确定性"
    print(f"\n运行模式: {mode}  (设置 ANTHROPIC_API_KEY 可启用完整 agent 工具调度)\n")

    if args.image:
        print(diagnose(args.image, args.question))
        return

    # 一键演示
    ct, pa = ensure_samples()
    print("【演示1】肺部 CT 结节检测与良恶性评估")
    print(diagnose(ct))
    print("\n\n【演示2】病理图像 -> 基因表达 -> 用药反应预测")
    print(diagnose(pa, question="该患者优先考虑哪种靶向/免疫治疗?"))


if __name__ == "__main__":
    main()
