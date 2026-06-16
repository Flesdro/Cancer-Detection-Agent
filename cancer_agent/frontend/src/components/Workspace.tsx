import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import type { DiagnoseResponse, Step, CTResult, PathologyResult } from '../api/client'
import { CTViz, PathologyViz } from './Viz'

type Selected = { type: 'sample'; id: string } | { type: 'file'; file: File } | null
type Msg = { role: 'user' | 'bot'; text: string; thinking?: boolean }

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

export function Workspace() {
  const { data: samples } = useQuery({ queryKey: ['samples'], queryFn: api.samples })
  const [selected, setSelected] = useState<Selected>(null)
  const [question, setQuestion] = useState('')
  const [running, setRunning] = useState(false)
  const [steps, setSteps] = useState<Step[]>([])
  const [stepDone, setStepDone] = useState(-1) // 已完成到第几步；length 表示全完成
  const [result, setResult] = useState<DiagnoseResponse | null>(null)
  const [error, setError] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)

  const selLabel = !selected ? '' : selected.type === 'sample'
    ? `已选择内置样本` : `已选择文件：${selected.file.name}`

  // 可分享演示直链：?run=ct | ?run=pathology 自动选样本并诊断
  const autoRan = useRef(false)
  useEffect(() => {
    if (autoRan.current || !samples?.length) return
    const auto = new URLSearchParams(location.search).get('run')
    if (auto === 'ct' || auto === 'pathology') {
      autoRan.current = true
      setSelected({ type: 'sample', id: auto })
    }
  }, [samples])
  useEffect(() => {
    if (autoRan.current && selected?.type === 'sample' && !running && !result) void run()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected])

  async function animate(s: Step[]) {
    setSteps(s); setStepDone(-1)
    for (let i = 0; i < s.length; i++) { setStepDone(i - 0.5); await sleep(430 + Math.random() * 240); setStepDone(i) }
    await sleep(180)
  }

  async function run() {
    if (!selected || running) return
    setRunning(true); setError(''); setResult(null)
    setSteps([{ k: 'init', label: 'Agent 启动', detail: '正在分析影像…' }]); setStepDone(-0.5)
    try {
      const data = selected.type === 'sample'
        ? await api.diagnoseSample(selected.id, question)
        : await api.diagnoseUpload(selected.file, question)
      await animate(data.steps)
      setResult(data)
    } catch (e) {
      setError((e as Error).message); setSteps([])
    } finally { setRunning(false) }
  }

  return (
    <section id="workspace" className="py-20" style={{ background: 'linear-gradient(180deg,transparent,rgba(13,20,38,.5),transparent)' }}>
      <div className="max-w-[1180px] mx-auto px-6">
        <div className="text-center max-w-[680px] mx-auto mb-11">
          <h2 className="text-[32px] tracking-tight">在线诊断工作台</h2>
          <p className="text-muted mt-3">选择内置样本或上传你的影像，观察 Agent 逐步推理，并就结果向它追问。</p>
        </div>

        <div className="grid lg:grid-cols-[340px_1fr] gap-6 items-start">
          {/* 输入侧 */}
          <div className="panel p-5.5 lg:sticky lg:top-[84px]">
            <h3 className="text-sm text-muted mb-3.5 font-semibold">① 选择影像</h3>
            <div className="flex flex-col gap-2.5">
              {samples?.map((s) => {
                const active = selected?.type === 'sample' && selected.id === s.id
                return (
                  <button key={s.id} onClick={() => { setSelected({ type: 'sample', id: s.id }); if (fileInput.current) fileInput.current.value = '' }}
                    className={'flex gap-3.5 items-center text-left p-3.5 rounded-xl border transition-all w-full ' +
                      (active ? 'border-teal bg-teal/[.08]' : 'border-line bg-bgSoft hover:border-teal/60 hover:-translate-y-px')}>
                    <span className="w-10 h-10 rounded-xl grid place-items-center text-xl shrink-0"
                      style={{ background: s.id === 'ct' ? 'rgba(56,189,248,.14)' : 'rgba(192,132,252,.14)' }}>{s.id === 'ct' ? '🫁' : '🧬'}</span>
                    <span><b className="text-sm block">{s.title}</b><small className="text-faint text-[11.5px] leading-snug block">{s.desc}</small></span>
                  </button>
                )
              })}
            </div>

            <div className="flex items-center gap-3 text-faint text-xs my-4.5"><span className="flex-1 h-px bg-line" />或<span className="flex-1 h-px bg-line" /></div>

            <label className="block border-[1.5px] border-dashed border-line rounded-2xl px-4.5 py-6 text-center cursor-pointer transition-all bg-bgSoft hover:border-teal hover:bg-teal/[.06]"
              onDragOver={(e) => { e.preventDefault() }}
              onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setSelected({ type: 'file', file: f }) }}>
              <input ref={fileInput} type="file" hidden accept=".npy,.png,.jpg,.jpeg,.tif,.tiff,.bmp"
                onChange={(e) => { const f = e.target.files?.[0]; if (f) setSelected({ type: 'file', file: f }) }} />
              <div className="text-[26px] text-teal">⬆</div>
              <p className="text-[13.5px] mt-2"><b className="text-white">拖拽影像到此</b> 或 <span className="text-teal">点击选择</span></p>
              <small className="text-faint text-[11.5px] block mt-1.5">支持 CT 体数据 .npy · 病理图 .png/.jpg/.tif</small>
            </label>

            <div className="mt-4.5">
              <label className="text-[12.5px] text-muted block mb-1.5">附加问题（可选）</label>
              <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="例：该患者是否适合 PARP 抑制剂？"
                className="w-full bg-bgSoft border border-line rounded-xl px-3.5 py-3 text-sm outline-none focus:border-teal" />
            </div>

            <button onClick={run} disabled={!selected || running}
              className="btn btn-primary w-full mt-4.5">{running ? '诊断中…' : !selected ? '选择影像后开始诊断' : result ? '重新诊断 →' : '开始诊断 →'}</button>
            <p className="text-xs text-faint mt-2.5 text-center min-h-4">{selLabel}</p>
          </div>

          {/* 输出侧 */}
          <div className="panel p-5.5 min-h-[420px]">
            {!steps.length && !result && !error && (
              <div className="text-center py-24 text-faint">
                <div className="text-5xl opacity-70">🩺</div>
                <p className="mt-3.5 text-[15px] text-muted">诊断结果将在这里呈现</p>
                <small className="text-[12.5px]">Agent 推理过程 · 影像预览 · 量化可视化 · 结构化报告 · 多轮问答</small>
              </div>
            )}

            {error && (
              <div className="flex gap-3.5 items-start p-3.5 rounded-xl border border-rose/60">
                <span className="text-rose">!</span><div><b className="block">诊断未完成</b><small className="text-faint">{error}</small></div>
              </div>
            )}

            {!!steps.length && (
              <div className="mb-2">
                <h3 className="text-sm text-muted mb-3.5 font-semibold">② Agent 推理过程</h3>
                <ul className="flex flex-col gap-2.5">
                  {steps.map((s, i) => {
                    const done = stepDone >= i, run = stepDone >= i - 0.5 && stepDone < i
                    return (
                      <li key={i} className={'flex gap-3.5 items-start p-3.5 rounded-xl bg-bgSoft border transition-all ' +
                        (done ? 'border-green/40' : 'border-line') + (stepDone >= i - 0.5 ? ' opacity-100' : ' opacity-40')}>
                        <span className={'w-[26px] h-[26px] rounded-lg shrink-0 grid place-items-center text-[13px] border ' +
                          (done ? 'bg-green border-green text-[#04121a]' : run ? 'border-teal text-teal step-spin' : 'bg-panel2 border-line')}>
                          {done ? '✓' : '◌'}</span>
                        <span><b className="text-sm block">{s.label}</b><small className="text-faint text-[12.5px]">{s.detail}</small></span>
                      </li>
                    )
                  })}
                </ul>
              </div>
            )}

            {result && stepDone >= steps.length - 1 && <ResultView data={result} />}
          </div>
        </div>
      </div>
    </section>
  )
}

function ResultView({ data }: { data: DiagnoseResponse }) {
  const isCT = data.modality === 'lung_ct'
  const [copied, setCopied] = useState(false)
  return (
    <div className="animate-fade-up mt-6 pt-6 border-t border-line">
      <div className="flex justify-between items-center gap-3 flex-wrap mb-4.5">
        <div>
          <span className="badge" style={isCT ? { background: 'rgba(56,189,248,.15)', color: '#38bdf8' } : { background: 'rgba(192,132,252,.15)', color: '#c084fc' }}>{data.modality_label}</span>
          <span className="text-faint text-[12.5px] ml-2.5">{data.source} · {data.elapsed_ms}ms · {data.agent_mode === 'llm' ? 'Claude' : '本地'}模式</span>
        </div>
        <span className="text-faint text-xs">{data.paper}</span>
      </div>

      <div className="grid lg:grid-cols-[auto_1fr] gap-5.5 mb-6">
        <figure className="bg-black border border-line rounded-2xl overflow-hidden w-full lg:w-[300px]">
          <img src={data.preview} alt="影像预览" className="block w-full" />
          <figcaption className="text-[11.5px] text-faint px-3 py-2.5 bg-bgSoft">
            {isCT ? `肺窗预览 · 切片 z=${data.preview_slice} · 圈注=候选结节（红高/黄中/绿低风险）`
              : `H&E 切片预览 · 采样 ${(data.result as PathologyResult).n_patches} 个组织图块`}
          </figcaption>
        </figure>
        {isCT ? <CTViz r={data.result as CTResult} /> : <PathologyViz r={data.result as PathologyResult} />}
      </div>

      <div>
        <div className="flex justify-between items-center">
          <h3 className="text-sm text-muted font-semibold">③ 结构化诊断报告</h3>
          <button className="btn btn-ghost btn-mini" onClick={() => { navigator.clipboard.writeText(data.report); setCopied(true); setTimeout(() => setCopied(false), 1600) }}>{copied ? '已复制 ✓' : '复制'}</button>
        </div>
        <pre className="mt-3 bg-[#070c17] border border-line rounded-2xl px-5 py-4.5 font-mono text-[12.5px] text-[#c3d2ee] whitespace-pre-wrap leading-relaxed max-h-[340px] overflow-auto">{data.report}</pre>
      </div>

      <Chat data={data} isCT={isCT} />
    </div>
  )
}

function Chat({ data, isCT }: { data: DiagnoseResponse; isCT: boolean }) {
  const [log, setLog] = useState<Msg[]>([])
  const [box, setBox] = useState('')
  const [busy, setBusy] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [log])

  const chips = isCT ? ['最可疑的结节是哪个？', '需要多久复查一次？', '这些结节是良性还是恶性？']
    : ['优先考虑哪种靶向/免疫药？', '这是什么分子分型？', '肿瘤区域占比多少？']

  async function send(q: string) {
    if (!q.trim() || busy) return
    setBox(''); setBusy(true)
    setLog((l) => [...l, { role: 'user', text: q }, { role: 'bot', text: 'Agent 正在思考…', thinking: true }])
    try {
      const res = await api.chat(q, data)
      setLog((l) => [...l.slice(0, -1), { role: 'bot', text: res.answer }])
    } catch (e) {
      setLog((l) => [...l.slice(0, -1), { role: 'bot', text: '请求失败：' + (e as Error).message }])
    } finally { setBusy(false) }
  }

  return (
    <div className="mt-6 border-t border-line pt-5.5">
      <h3 className="text-sm text-muted font-semibold mb-3.5">④ 向 Agent 追问</h3>
      <div className="flex flex-col gap-2.5 mb-3.5">
        {log.map((m, i) => (
          <div key={i} className={'max-w-[88%] px-3.5 py-2.5 rounded-2xl text-[13.5px] whitespace-pre-wrap ' +
            (m.role === 'user' ? 'self-end text-[#04121a] rounded-br-sm' : 'self-start bg-bgSoft border border-line rounded-bl-sm ' + (m.thinking ? 'text-faint' : 'text-ink'))}
            style={m.role === 'user' ? { background: 'linear-gradient(135deg,#2fe0c5,#38bdf8)' } : {}}>{m.text}</div>
        ))}
        <div ref={endRef} />
      </div>
      <div className="flex gap-2.5">
        <input value={box} onChange={(e) => setBox(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && send(box)}
          placeholder="基于上面的结果继续提问…" className="flex-1 bg-bgSoft border border-line rounded-xl px-3.5 py-3 text-sm outline-none focus:border-teal" />
        <button className="btn btn-primary btn-mini" onClick={() => send(box)} disabled={busy}>发送</button>
      </div>
      <div className="flex gap-2 flex-wrap mt-3">
        {chips.map((c) => (
          <span key={c} onClick={() => send(c)} className="text-xs px-3 py-1.5 rounded-full bg-bgSoft border border-line text-muted cursor-pointer hover:border-teal hover:text-white transition-all">{c}</span>
        ))}
      </div>
    </div>
  )
}
