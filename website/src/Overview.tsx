import { useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowUpRight, Menu, X, Play, Database, ScanLine, Layers3, Crosshair, ChartNoAxesCombined } from 'lucide-react'
import { motion } from 'framer-motion'
import { Brand, GithubIcon, repository } from './shared'

const links = [
  ['overview', 'Overview'], ['how-it-works', 'How It Works'],
  ['model', 'AI Model'], ['results', 'Results'], ['demo', 'Demo']
]

export function Header() {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState('overview')
  const toggle = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    function update() {
      const id = links.filter(([id]) => (document.getElementById(id)?.getBoundingClientRect().top ?? Infinity) < 160).at(-1)
      setActive(id?.[0] ?? 'overview')
    }
    update()
    window.addEventListener('scroll', update, { passive: true })
    return () => window.removeEventListener('scroll', update)
  }, [])
  return <header onKeyDown={e => {
    if (e.key === 'Escape' && open) { setOpen(false); toggle.current?.focus() }
  }} onBlur={e => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false) }}
    onClick={e => { if ((e.target as Element).closest('a')) setOpen(false) }}>
    <div className="wrap flex h-full items-center justify-between">
      <Brand />
      <button className="menu" aria-label={open ? 'Close menu' : 'Open menu'} ref={toggle}
        aria-controls="nav" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? <X /> : <Menu />}
      </button>
      <nav id="nav" aria-label="Main navigation" className={open ? 'open' : ''}>
        {links.map(([id, label]) => <a href={'#' + id} key={id} aria-current={active === id ? 'location' : undefined}>{label}</a>)}
        <a className="github" href={repository} target="_blank" rel="noreferrer"><GithubIcon /> GitHub <ArrowUpRight size={16} /></a>
      </nav>
    </div>
  </header>
}

function CameraPreview() {
  return <div className="preview" role="img" aria-label="Illustrative surveillance preview of a shopper reaching for an item. Decorative scan overlay, not model output.">
    <div className="camera"><span /> CAM 01 <b>/</b> PREVIEW</div>
    <div className="focus-frame">
      <i /><i /><i /><i />
      <div className="scan" />
      <div className="analysis-label">
        <ScanLine size={23} strokeWidth={1.7} />
        <div><strong>Clip analysis</strong><small>R3D-18 &nbsp;·&nbsp; 16 frames</small></div>
        <div className="wave">{[6,12,21,10,16,28,17,9,18,13,6].map((height,i) => <span key={i} style={{ height }} />)}</div>
      </div>
    </div>
  </div>
}

const facts = [
  { icon: Database, value: '182', label: 'Dataset videos' },
  { icon: Layers3, value: 'R3D-18', label: 'Model architecture' },
  { icon: Crosshair, value: '85.2%', label: 'Test accuracy' },
  { icon: ChartNoAxesCombined, value: '83.3%', label: 'Test F1-score' }
]

export function Overview() {
  return <section id="overview" aria-label="Overview">
    <div className="hero">
      <CameraPreview />
      <div className="wrap">
        <motion.div className="hero-copy" initial={{ y: 8 }} animate={{ y: 0 }} transition={{ duration: .55 }}>
          <div className="eyebrow"><span /> AI-powered video analysis</div>
          <h1>Intelligent Surveillance.<br /><span>Proactive Detection.</span></h1>
          <p>Our AI model analyzes motion across video frames to flag potential shoplifting behavior for human review.</p>
          <div className="actions flex gap-4">
            <a href="#demo" className="button primary"><Play size={16} fill="currentColor" />View Demo</a>
            <a href="#how-it-works" className="button secondary">Explore the Project <ArrowDown size={17} /></a>
          </div>
        </motion.div>
      </div>
    </div>
    <div className="fact-strip">
      <dl className="wrap grid grid-cols-2 md:grid-cols-4">
        {facts.map(({ icon: Icon, value, label }) => <div className="fact" key={label}>
          <dt><Icon size={25} strokeWidth={1.7} aria-hidden />{label}</dt>
          <dd>{value}</dd>
        </div>)}
      </dl>
    </div>
  </section>
}
