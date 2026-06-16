"""
追问服务层：基于上一次诊断的结构化结果回答临床医生的追问。
  - 有 ANTHROPIC_API_KEY：Claude 结合结构化结果作答。
  - 否则：本地确定性规则问答（离线可用）。
"""
from __future__ import annotations
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ANTHROPIC_API_KEY, LLM_MODEL, EMS_THRESHOLD       # noqa: E402


def answer_question(question: str, context: dict) -> dict:
    if ANTHROPIC_API_KEY:
        try:
            return {"answer": _answer_llm(question, context), "mode": "llm"}
        except Exception as e:  # noqa: BLE001
            return {"answer": _answer_local(question, context) + f"\n\n（LLM 模式异常已回退本地：{e}）",
                    "mode": "local"}
    return {"answer": _answer_local(question, context), "mode": "local"}


def _answer_llm(question: str, context: dict) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    sys_p = ("你是肿瘤影像辅助诊断 Agent。以下是上一步的结构化诊断结果（JSON）。"
             "请结合它用中文简洁、循证地回答临床医生的追问，并在结尾提醒结果仅供参考、不能替代医生诊断。")
    msg = f"诊断结果：\n{json.dumps(context, ensure_ascii=False)}\n\n医生的问题：{question}"
    resp = client.messages.create(model=LLM_MODEL, max_tokens=900, system=sys_p,
                                  messages=[{"role": "user", "content": msg}])
    return "".join(b.text for b in resp.content if b.type == "text")


def _answer_local(question: str, context: dict) -> str:
    r = context.get("result", {})
    mod = context.get("modality")
    q = question
    out = []
    if mod == "lung_ct":
        nods = r.get("nodules", [])
        high = [n for n in nods if n["malignancy"] >= 0.6]
        if any(w in q for w in ["恶性", "良性", "风险", "癌", "危险"]):
            if high:
                n = high[0]
                out.append(f"检出 {len(high)} 个高风险结节，最可疑为结节#{n['id']}："
                           f"直径 {n['diameter_mm']}mm、{n['texture']}、恶性概率 {n['malignancy']}。"
                           f"建议尽快胸外科/呼吸科会诊，考虑 PET-CT 或穿刺活检明确性质。")
            else:
                out.append("当前未见明显高危结节，整体风险偏低，建议按年度低剂量 CT 常规随访。")
        elif any(w in q for w in ["随访", "复查", "多久", "观察"]):
            out.append("建议：高风险结节尽快进一步检查；中风险 3 个月内薄层 CT 复查观察生长趋势；低风险 6–12 个月随访。")
        elif any(w in q for w in ["大小", "直径", "体积", "哪个", "最大"]):
            if nods:
                big = max(nods, key=lambda n: n["diameter_mm"])
                out.append(f"最大结节为#{big['id']}，直径 {big['diameter_mm']}mm、体积 {big['volume_mm3']}mm³、"
                           f"位置(z,y,x) {big['center_voxel']}。")
            else:
                out.append("本次未检出符合标准(3–40mm)的候选结节。")
        else:
            out.append(r.get("note", "请结合报告中的结节明细与风险评估查看。"))
    elif mod == "pathology":
        drugs = r.get("drug_responses", [])
        rec = r.get("recommended", [])
        if any(w in q for w in ["用药", "药", "靶向", "免疫", "治疗", "方案", "PARP", "EGFR", "HER2"]):
            if rec:
                top = drugs[0]
                out.append(f"按 ENLIGHT 评分（阈值 {EMS_THRESHOLD}），潜在响应药物为：{ '、'.join(rec) }。"
                           f"匹配分最高的是 {top['drug']}（靶点 {top['target']}，EMS={top['ems']}）。"
                           f"建议结合 NGS 基因检测与临床指南确认后开展个体化方案讨论。")
            else:
                out.append("当前药物面板内无明显匹配（所有 EMS 均低于阈值），建议扩大检测范围或评估临床试验入组。")
        elif any(w in q for w in ["分型", "基因", "通路", "表达", "免疫浸润", "HRD"]):
            gs = r.get("gene_summary", {})
            out.append("分子特征代理指标：" + "；".join(f"{k} {v}" for k, v in gs.items()) + "。")
        elif any(w in q for w in ["肿瘤", "占比", "区域"]):
            out.append(f"估计肿瘤区域占比约 {r.get('tumor_fraction', 0):.0%}（采样 {r.get('n_patches')} 个图块）。")
        else:
            out.append(r.get("note", "请结合报告中的分子特征与用药匹配查看。"))
    else:
        out.append("请先完成一次影像诊断，我会基于结果回答你的追问。")
    out.append("※ 以上为辅助分析，仅供临床医生参考，不能替代医生诊断。")
    return "\n".join(out)
