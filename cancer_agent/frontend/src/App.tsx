import { useQuery } from '@tanstack/react-query'
import { api } from './api/client'
import { Workspace } from './components/Workspace'

function ModeBadge() {
  const { data } = useQuery({ queryKey: ['health'], queryFn: api.health })
  const label = !data ? '· 连接中' : data.mode === 'llm' ? '· Claude 协调模式' : '· 本地确定性模式'
  return <span className="text-xs px-3 py-1.5 rounded-full border border-line text-teal whitespace-nowrap">{label}</span>
}

function Nav() {
  return (
    <header className="sticky top-0 z-50 bg-bg/80 backdrop-blur-xl border-b border-line">
      <div className="max-w-[1180px] mx-auto px-6 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span className="grid place-items-center w-[42px] h-[42px] rounded-xl text-[#04121a]"
            style={{ background: 'linear-gradient(135deg,#2fe0c5,#38bdf8)', boxShadow: '0 8px 22px -8px #38bdf8' }}>
            <svg viewBox="0 0 32 32" width="26" height="26">
              <circle cx="16" cy="18" r="9" fill="none" stroke="currentColor" strokeWidth="2" />
              <path d="M11 18h10M16 13v10" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            </svg>
          </span>
          <div>
            <strong className="block text-[17px] tracking-wide">OncoAgent</strong>
            <small className="block text-muted text-[11.5px]">多模态肿瘤辅助诊断 Agent</small>
          </div>
        </div>
        <nav className="flex items-center gap-6 text-sm text-muted">
          <a href="#pipeline" className="hidden md:inline hover:text-white">技术通路</a>
          <a href="#workspace" className="hidden md:inline hover:text-white">在线诊断</a>
          <a href="#arch" className="hidden md:inline hover:text-white">Agent 架构</a>
          <ModeBadge />
        </nav>
      </div>
    </header>
  )
}

function Hero() {
  return (
    <section className="relative overflow-hidden border-b border-line hero-grid">
      <div className="absolute inset-0" style={{
        background:
          'radial-gradient(60% 60% at 78% 10%,rgba(56,189,248,.16),transparent 60%),' +
          'radial-gradient(50% 55% at 12% 90%,rgba(176,124,255,.16),transparent 60%)',
      }} />
      <div className="relative max-w-[1180px] mx-auto px-6 pt-20 pb-16 grid lg:grid-cols-[1.15fr_.85fr] gap-12 items-center">
        <div>
          <span className="inline-block text-xs tracking-[2px] uppercase text-teal px-3 py-1.5 rounded-full border border-teal/30 bg-teal/5">
            国际创新大赛 · 多模态医学 AI
          </span>
          <h1 className="text-[44px] lg:text-[50px] leading-[1.12] font-extrabold mt-5 mb-4 tracking-tight">
            上传一张影像，<br /><span className="grad-text">让 Agent 完成识别与诊断</span>
          </h1>
          <p className="text-muted text-[16.5px] max-w-[560px]">
            融合两篇深度学习论文的完整算法通路，由 LLM 作为协调大脑，把肺部 CT 结节检测与
            病理基因表达—用药预测封装为可调用工具，实现
            <b className="text-white"> 「识别病灶 → 量化诊断 → 出具报告 → 多轮问答」</b> 的端到端闭环。
          </p>
          <div className="flex gap-3.5 my-7 flex-wrap">
            <a href="#workspace" className="btn btn-primary">开始诊断 ↓</a>
            <a href="#pipeline" className="btn btn-ghost">了解技术通路</a>
          </div>
          <div className="flex gap-3.5 flex-wrap">
            {[
              ['#38bdf8', '论文二', '肺癌辅助诊断平台 · CT 结节检测'],
              ['#c084fc', '论文一', '癌症治疗反应预测 · ENLIGHT-DeepPT'],
            ].map(([c, t, s]) => (
              <div key={t} className="flex items-center gap-3 px-4 py-2.5 border border-line rounded-2xl bg-white/[.025]">
                <span className="w-2.5 h-2.5 rounded-full" style={{ background: c, boxShadow: `0 0 12px ${c}` }} />
                <div><b className="text-[13.5px] text-white">{t}</b><small className="block text-faint text-[11.5px]">{s}</small></div>
              </div>
            ))}
          </div>
        </div>
        <div className="panel p-6 shadow-glow" style={{ background: 'linear-gradient(180deg,#101a30,#0d1426)' }}>
          <div className="flex items-center gap-3 text-sm text-muted mb-5">
            <span className="text-[11.5px] text-teal border border-teal/30 px-2.5 py-1 rounded-lg">影像输入</span>
            <span>CT 体数据 / H&E 病理切片</span>
          </div>
          <div className="flex items-center gap-2 flex-wrap mb-6">
            {['识别模态', '检测/分割', '量化诊断', '诊断报告'].map((n, i, a) => (
              <span key={n} className="contents">
                <span className={'text-[12.5px] px-3 py-2 rounded-lg border border-line ' + (i === a.length - 1 ? 'text-white' : 'bg-panel2')}
                  style={i === a.length - 1 ? { background: 'linear-gradient(135deg,rgba(47,224,197,.18),rgba(56,189,248,.18))', borderColor: 'rgba(47,224,197,.4)' } : {}}>{n}</span>
                {i < a.length - 1 && <span className="text-faint">→</span>}
              </span>
            ))}
          </div>
          <div className="grid grid-cols-3 gap-3.5 border-t border-line pt-5">
            {[['2', '循证通路'], ['5000', '基因表达维度'], ['0.54', 'EMS 用药阈值']].map(([n, l]) => (
              <div key={l}><b className="block text-[26px] grad-text">{n}</b><small className="text-faint text-xs">{l}</small></div>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}

function Pipelines() {
  const cards = [
    {
      cls: 'from-ct', icon: '🫁', accent: '#38bdf8', title: '肺部 CT · 结节检测与良恶性评估',
      sub: '论文二《基于深度学习的肺癌辅助诊断平台》',
      steps: ['预处理：重采样 / HU 裁剪(-1000~400) / 归一化', '肺实质分割：HU 阈值 + 形态学开运算',
        '结节候选检测：连通域标记 + 直径过滤(3–40mm)', '量化：等效直径 / 体积 / 平均密度 / 毛刺度',
        '良恶性评估：影像组学特征 → logistic 恶性概率'],
      foot: '输出：每个结节的坐标、直径、体积、密度、置信度、恶性概率与风险分层',
    },
    {
      cls: 'from-path', icon: '🧬', accent: '#c084fc', title: 'H&E 病理 · 基因表达与个体化用药',
      sub: '论文一《基于深度学习的癌症治疗反应预测系统》',
      steps: ['分块采样：Sobel 过滤背景 + 染色归一化', 'DeepPT：ResNet50 → 自编码器512维 → MLP',
        '基因表达谱：预测 5000 维表达 Y', '通路解读：增殖 / 免疫浸润 / DNA修复缺陷 / HER2',
        'ENLIGHT 用药匹配：逐药计算 EMS（阈值 0.54）'],
      foot: '输出：分子特征摘要、各候选药物 EMS 排序与潜在响应药物推荐',
    },
  ]
  return (
    <section id="pipeline" className="max-w-[1180px] mx-auto px-6 py-20">
      <div className="text-center max-w-[680px] mx-auto mb-11">
        <h2 className="text-[32px] tracking-tight">两条循证诊断通路</h2>
        <p className="text-muted mt-3">一条负责<b className="text-white">识别</b>（病灶在哪、是不是癌），一条负责<b className="text-white">诊断</b>（分子分型、该用什么药），由 Agent 统一调度。</p>
      </div>
      <div className="grid md:grid-cols-2 gap-6">
        {cards.map((c) => (
          <article key={c.title} className="panel p-7 relative overflow-hidden">
            <div className="absolute top-0 left-0 right-0 h-[3px]" style={{ background: `linear-gradient(90deg,${c.accent},transparent)` }} />
            <header className="flex gap-3.5 items-start mb-4.5">
              <span className="text-3xl">{c.icon}</span>
              <div><h3 className="text-lg">{c.title}</h3><small className="text-faint text-[12.5px]">{c.sub}</small></div>
            </header>
            <ol className="flex flex-col gap-2.5 mt-2">
              {c.steps.map((s, i) => (
                <li key={i} className="relative pl-11 pr-3.5 py-2.5 bg-bgSoft border border-line rounded-xl text-[13.5px] text-muted">
                  <span className="absolute left-3 top-1/2 -translate-y-1/2 w-[22px] h-[22px] rounded-md grid place-items-center text-xs font-bold text-[#04121a]"
                    style={{ background: c.accent }}>{i + 1}</span>{s}
                </li>
              ))}
            </ol>
            <footer className="mt-4.5 pt-4 border-t border-dashed border-line text-[13px] text-faint">{c.foot}</footer>
          </article>
        ))}
      </div>
    </section>
  )
}

function Architecture() {
  return (
    <section id="arch" className="max-w-[1180px] mx-auto px-6 py-20">
      <div className="text-center max-w-[680px] mx-auto mb-11">
        <h2 className="text-[32px] tracking-tight">Agent 架构</h2>
        <p className="text-muted mt-3">LLM 作为协调大脑，把两条诊断通路封装为 function-calling 工具；离线时自动降级为确定性规则调度。</p>
      </div>
      <div className="max-w-[760px] mx-auto flex flex-col items-center gap-2">
        <div className="text-center border border-line rounded-2xl px-7 py-5 w-full"
          style={{ background: 'linear-gradient(135deg,rgba(47,224,197,.12),rgba(124,140,255,.12))' }}>
          <span className="text-3xl">🧠</span>
          <b className="block text-[17px] mt-1">协调大脑 (Claude)</b>
          <small className="text-muted">判断模态 → 调度工具 → 综合报告 → 回答追问</small>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5 w-full mt-4.5">
          {[['detect_modality', '识别 CT / 病理'], ['run_lung_ct', '肺部 CT 结节通路'], ['run_pathology', '病理→基因→用药通路']].map(([t, s]) => (
            <div key={t} className="panel p-4 text-center font-mono text-[13.5px] text-teal">{t}<small className="block font-sans text-faint text-[11.5px] mt-1.5">{s}</small></div>
          ))}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5 w-full mt-5">
          {[['真实深度模型', '装 torch + 权重 → ResNet50 / 3D-CNN / U-Net'], ['影像分析后端', 'scipy/numpy/PIL → 可解释量化指标'], ['Agent 调度', '有 API key → Claude；否则本地确定性']].map(([t, s]) => (
            <div key={t} className="bg-bgSoft border border-line rounded-xl p-4 text-center"><b className="text-[13.5px]">{t}</b><small className="block text-faint text-[11.5px] mt-1.5">{s}</small></div>
          ))}
        </div>
      </div>
    </section>
  )
}

function Footer() {
  return (
    <footer className="border-t border-line py-10 px-6 text-center bg-bgSoft">
      <p className="max-w-[760px] mx-auto text-[13px] text-amber bg-amber/[.06] border border-amber/20 rounded-xl px-4.5 py-3.5">
        ⚠ 本系统为算法演示与科研辅助原型，缺省后端用经典图像处理产出可解释量化指标，<b className="text-white">非经临床验证的诊断模型</b>。所有输出仅供临床医生参考，不能替代医生诊断。
      </p>
      <p className="text-faint text-[12.5px] mt-4">OncoAgent · 多模态肿瘤辅助诊断 Agent · 国际创新大赛参赛作品 · React + FastAPI</p>
    </footer>
  )
}

export default function App() {
  return (
    <>
      <Nav />
      <Hero />
      <Pipelines />
      <Workspace />
      <Architecture />
      <Footer />
    </>
  )
}
