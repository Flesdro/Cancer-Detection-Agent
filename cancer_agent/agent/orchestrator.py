"""
Agent 协调大脑。

工作方式：
  - 给定影像路径（和可选的医生问题），Agent 先判断模态，再调用对应诊断工具，
    最后把结构化结果综合成一份可读的诊断报告，并能就结果多轮问答。

两种运行模式（自动选择）：
  * LLM 模式：若设置了 ANTHROPIC_API_KEY，使用 Claude 做工具调度 + 报告撰写（真正的 agent 闭环）。
  * 本地模式：无 API key 时用确定性规则调度工具并模板化生成报告，保证离线可演示。
"""
from __future__ import annotations
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LLM_MODEL, ANTHROPIC_API_KEY      # noqa: E402
from agent.tools import TOOL_IMPL, TOOL_SCHEMAS, detect_modality  # noqa: E402

SYSTEM_PROMPT = """你是一个肿瘤影像辅助诊断 Agent，融合两条循证通路：
1) 肺部CT结节检测与良恶性评估；2) 病理→基因表达→个体化用药反应预测(ENLIGHT-DeepPT)。
你会调用提供的工具获取量化结果，然后撰写结构化中文诊断报告。
报告须包含：影像所见、量化指标、风险评估、用药/随访建议。
重要：你是“辅助诊断”工具，必须在结尾声明结果仅供临床医生参考，不能替代医生诊断。"""


# ============================================================
# LLM 模式：真正的工具调用循环
# ============================================================
def _run_with_llm(image_path: str, question: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    user_msg = (f"请对影像文件进行癌症辅助诊断并出具报告。\n影像路径: {image_path}\n"
                f"{'医生附加问题: ' + question if question else ''}")
    messages = [{"role": "user", "content": user_msg}]

    for _ in range(6):                               # 最多 6 轮工具调用
        resp = client.messages.create(
            model=LLM_MODEL, max_tokens=2000,
            system=SYSTEM_PROMPT, tools=TOOL_SCHEMAS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":
            # 没有更多工具调用，输出最终文本
            return "".join(b.text for b in resp.content if b.type == "text")

        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                impl = TOOL_IMPL.get(block.name)
                out = impl(**block.input) if impl else {"error": "未知工具"}
                tool_results.append({
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": json.dumps(out, ensure_ascii=False)})
        messages.append({"role": "user", "content": tool_results})
    return "（达到最大工具调用轮数）"


# ============================================================
# 本地模式：规则调度 + 模板报告
# ============================================================
def _run_local(image_path: str, question: str) -> str:
    modality = detect_modality(image_path)["modality"]
    if modality == "lung_ct":
        result = TOOL_IMPL["run_lung_ct"](image_path)
        return render_lung_report(result, question)
    if modality == "pathology":
        result = TOOL_IMPL["run_pathology"](image_path)
        return render_pathology_report(result, question)
    return f"无法识别影像模态: {image_path}"


# ============================================================
# 报告渲染（本地模式 / 也可作为 LLM 输出的兜底模板）
# ============================================================
def render_lung_report(r: dict, question: str = "") -> str:
    if "error" in r:
        return "诊断失败: " + r["error"]
    lines = ["=" * 60, "肺部 CT 结节辅助诊断报告", "=" * 60,
             f"影像维度: {r['shape']}  体素间距: {r['spacing']} mm",
             f"分析后端: {r['backend']}",
             f"检出候选结节: {r['n_nodules']} 个   整体风险: {r['overall_risk']}",
             "-" * 60]
    if not r["nodules"]:
        lines.append("【影像所见】未检出符合临床标准(直径3-40mm)的候选结节。")
    else:
        lines.append("【结节明细】")
        for n in r["nodules"]:
            lines.append(
                f"  结节#{n['id']}: 直径 {n['diameter_mm']}mm  体积 {n['volume_mm3']}mm³  "
                f"密度 {n['mean_hu']}HU  {n['texture']}\n"
                f"            位置(z,y,x) {n['center_voxel']}  置信度 {n['confidence']}  "
                f"恶性概率 {n['malignancy']}  -> {n['risk']}")
    lines += ["-" * 60, "【风险评估与建议】"]
    high = [n for n in r["nodules"] if n["malignancy"] >= 0.6]
    mid = [n for n in r["nodules"] if 0.35 <= n["malignancy"] < 0.6]
    if high:
        lines.append(f"  ⚠ {len(high)} 个高风险结节，建议尽快胸外科/呼吸科会诊，"
                     f"考虑 PET-CT 或穿刺活检明确性质。")
    if mid:
        lines.append(f"  • {len(mid)} 个中风险结节，建议 3 个月内薄层CT随访观察生长趋势。")
    if not high and not mid:
        lines.append("  • 未见明显高危结节，建议按年度低剂量CT常规筛查。")
    if question:
        lines += ["-" * 60, f"【针对问题】{question}",
                  "  （本地模式为模板回答；配置 ANTHROPIC_API_KEY 后可由模型结合结果作答）"]
    lines += ["-" * 60, "※ 本报告由AI辅助诊断Agent生成，仅供临床医生参考，不能替代医生诊断。"]
    return "\n".join(lines)


def render_pathology_report(r: dict, question: str = "") -> str:
    if "error" in r:
        return "诊断失败: " + r["error"]
    lines = ["=" * 60, "病理图像 - 基因表达 - 用药反应 辅助诊断报告", "=" * 60,
             f"分析后端: {r['backend']}",
             f"采样组织图块: {r['n_patches']}   肿瘤区域占比(估计): {r['tumor_fraction']:.0%}",
             "-" * 60, "【分子特征摘要(代理指标)】"]
    for k, v in r["gene_summary"].items():
        lines.append(f"  {k}: {v}")
    lines += ["-" * 60, "【候选药物匹配(ENLIGHT EMS, 阈值0.54)】"]
    for d in r["drug_responses"]:
        flag = "✓ 潜在响应" if d["responder"] else "  非响应"
        lines.append(f"  {flag}  {d['drug']:<24} 靶点 {d['target']:<8} EMS={d['ems']}")
    lines += ["-" * 60, "【用药建议】"]
    if r["recommended"]:
        lines.append(f"  推荐优先评估: {', '.join(r['recommended'])}")
        lines.append("  建议结合基因检测(NGS)与临床指南确认，开展个体化方案讨论。")
    else:
        lines.append("  当前面板内无明显匹配药物，建议扩大检测范围或参加临床试验。")
    if question:
        lines += ["-" * 60, f"【针对问题】{question}",
                  "  （本地模式为模板回答；配置 ANTHROPIC_API_KEY 后可由模型结合结果作答）"]
    lines += ["-" * 60, "※ 本报告由AI辅助诊断Agent生成，仅供临床医生参考，不能替代医生诊断。"]
    return "\n".join(lines)


# ============================================================
# 对外统一入口
# ============================================================
def diagnose(image_path: str, question: str = "") -> str:
    """Agent 主入口：自动选择 LLM/本地模式完成诊断并返回报告文本。"""
    if ANTHROPIC_API_KEY:
        try:
            return _run_with_llm(image_path, question)
        except Exception as e:                       # noqa: BLE001
            return (f"[LLM模式异常，回退本地模式: {e}]\n\n" + _run_local(image_path, question))
    return _run_local(image_path, question)
