import { useEffect, useState } from 'react'
import type { CTResult, PathologyResult } from '../api/client'

const riskColor = (m: number) => (m >= 0.6 ? '#ff5d6c' : m >= 0.35 ? '#ffb74d' : '#43d39e')

/** 环形仪表：恶性概率 */
function Gauge({ value }: { value: number }) {
  const [shown, setShown] = useState(0)
  const C = 314
  useEffect(() => {
    let raf = 0
    const start = performance.now()
    const tick = (t: number) => {
      const p = Math.min(1, (t - start) / 1100)
      setShown(value * (1 - Math.pow(1 - p, 3))) // easeOutCubic
      if (p < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [value])
  const col = riskColor(value)
  return (
    <div className="relative w-[120px] h-[120px] shrink-0">
      <svg width="120" height="120" viewBox="0 0 120 120" style={{ transform: 'rotate(-90deg)' }}>
        <circle cx="60" cy="60" r="50" fill="none" stroke="#16223d" strokeWidth="11" />
        <circle cx="60" cy="60" r="50" fill="none" stroke={col} strokeWidth="11" strokeLinecap="round"
          strokeDasharray={C} strokeDashoffset={C * (1 - shown)} />
      </svg>
      <div className="absolute inset-0 grid place-content-center text-center">
        <b className="text-[26px]" style={{ color: col }}>{Math.round(shown * 100)}%</b>
        <small className="text-[11px] text-faint">最高恶性概率</small>
      </div>
    </div>
  )
}

function Block({ title, extra, children }: { title: string; extra?: string; children: React.ReactNode }) {
  return (
    <div className="bg-bgSoft border border-line rounded-2xl px-4.5 py-4">
      <h4 className="text-[13px] text-muted mb-3.5 font-semibold flex justify-between">
        <span>{title}</span>{extra && <span className="text-faint font-normal">{extra}</span>}
      </h4>
      {children}
    </div>
  )
}

export function CTViz({ r }: { r: CTResult }) {
  const high = r.nodules.filter((n) => n.malignancy >= 0.6).length
  const mid = r.nodules.filter((n) => n.malignancy >= 0.35 && n.malignancy < 0.6).length
  const low = r.n_nodules - high - mid
  const top = r.nodules[0]
  return (
    <div className="flex flex-col gap-4.5">
      <Block title="整体风险评估" extra={`检出 ${r.n_nodules} 个候选结节`}>
        <div className="flex items-center gap-4.5">
          <Gauge value={top ? top.malignancy : 0} />
          <div className="text-sm text-muted">
            {[['#ff5d6c', '高风险', high], ['#ffb74d', '中风险', mid], ['#43d39e', '低风险', low]].map(([c, l, n]) => (
              <div key={l as string} className="flex items-center gap-2 my-1">
                <i className="w-2.5 h-2.5 rounded-full inline-block" style={{ background: c as string }} />{l} {n} 个
              </div>
            ))}
          </div>
        </div>
      </Block>
      <Block title="结节明细">
        {r.nodules.length ? (
          <table className="w-full border-collapse text-[12.5px]">
            <thead>
              <tr className="text-faint">
                {['编号', '直径', '体积mm³', 'HU', '类型', '恶性', '风险'].map((h) => (
                  <th key={h} className="text-left font-medium py-2 px-1.5 border-b border-line">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {r.nodules.map((n) => (
                <tr key={n.id} className="border-b border-line/50">
                  <td className="py-2.5 px-1.5">#{n.id}</td>
                  <td className="py-2.5 px-1.5">{n.diameter_mm}mm</td>
                  <td className="py-2.5 px-1.5">{n.volume_mm3}</td>
                  <td className="py-2.5 px-1.5">{n.mean_hu}</td>
                  <td className="py-2.5 px-1.5">{n.texture}</td>
                  <td className="py-2.5 px-1.5">{(n.malignancy * 100).toFixed(0)}%</td>
                  <td className="py-2.5 px-1.5">
                    <span className="text-[11px] px-2.5 py-0.5 rounded-full font-semibold"
                      style={{ background: `${riskColor(n.malignancy)}28`, color: riskColor(n.malignancy) }}>{n.risk}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <p className="text-faint text-[13px]">未检出符合标准(3–40mm)的候选结节。</p>}
      </Block>
    </div>
  )
}

export function PathologyViz({ r }: { r: PathologyResult }) {
  const [mounted, setMounted] = useState(false)
  useEffect(() => { const t = setTimeout(() => setMounted(true), 60); return () => clearTimeout(t) }, [])
  const gmap: Record<string, string> = {
    '增殖活性': '#ff5d6c', '免疫浸润': '#38bdf8', 'DNA修复缺陷(HRD代理)': '#b07cff', 'HER2样表型': '#ffb74d',
  }
  const maxEms = Math.max(...r.drug_responses.map((d) => d.ems), 0.8)
  return (
    <div className="flex flex-col gap-4.5">
      <Block title="分子特征（通路活性代理）" extra={`肿瘤区域占比 ${(r.tumor_fraction * 100).toFixed(0)}%`}>
        {Object.entries(r.gene_summary).map(([k, v]) => (
          <div key={k} className="my-2.5">
            <div className="flex justify-between text-[13px] mb-1.5"><span>{k}</span><b className="text-white">{(v * 100).toFixed(0)}</b></div>
            <div className="h-2.5 rounded-md bg-panel2 overflow-hidden">
              <div className="h-full rounded-md bar-fill" style={{ width: mounted ? `${v * 100}%` : 0, background: gmap[k] || '#2fe0c5' }} />
            </div>
          </div>
        ))}
      </Block>
      <Block title="ENLIGHT 用药匹配 (EMS)" extra="阈值 0.54">
        {r.drug_responses.map((d) => {
          const pct = (d.ems / maxEms) * 100
          const thr = (0.54 / maxEms) * 100
          return (
            <div key={d.drug} className="my-3">
              <div className="flex justify-between text-[13px] mb-1.5">
                <span>{d.drug} <small className="text-faint">· {d.target}</small>
                  <span className="text-[11px] px-2 py-0.5 rounded-md ml-2"
                    style={d.responder ? { background: 'rgba(67,211,158,.16)', color: '#43d39e' } : { background: 'rgba(120,140,180,.12)', color: '#5e6f92' }}>
                    {d.responder ? '潜在响应' : '非响应'}</span>
                </span>
                <b className="text-white">{d.ems}</b>
              </div>
              <div className="h-3 rounded-md bg-panel2 overflow-hidden relative">
                <div className="h-full rounded-md bar-fill" style={{
                  width: mounted ? `${pct}%` : 0,
                  background: d.responder ? 'linear-gradient(90deg,#43d39e,#2fe0c5)' : '#5e6f92',
                }} />
                <div className="absolute top-0 bottom-0 w-0.5" style={{
                  left: `${thr}%`,
                  background: 'repeating-linear-gradient(180deg,#ffb74d,#ffb74d 4px,transparent 4px,transparent 8px)',
                }} />
              </div>
            </div>
          )
        })}
        <p className="text-[11.5px] text-amber mt-1.5">▮ 虚线为响应阈值 0.54；越过阈值且填充为绿色者判为潜在响应药物。</p>
      </Block>
    </div>
  )
}
