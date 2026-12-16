import { useEffect, useRef, useState } from 'react'
import { FileVideo, LoaderCircle, RefreshCw, ScanLine, ShieldCheck, UploadCloud, X } from 'lucide-react'
import { Heading } from './shared'

type Status = { ready: true, name: string, threshold: number } | { ready: false, error: string }
type Report = { score: number, review: boolean, start: number, end: number, windows: number, name: string, threshold: number }
const percentage = (v: number) => (v * 100).toFixed(2) + '%'
const offline = 'Inference unavailable. Start the Python API and check the connection.'

export function Demo() {
  const [status, setStatus] = useState<Status>()
  const [file, setFile] = useState<File>()
  const [url, setUrl] = useState<string>()
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<Report>()
  const [previewError, setPreviewError] = useState(false)
  const video = useRef<HTMLVideoElement>(null)
  const input = useRef<HTMLInputElement>(null)

  async function connect() {
    setStatus(undefined)
    try {
      const response = await fetch('/api/status', { signal: AbortSignal.timeout(6000), cache: 'no-store' })
      if (!response.ok) throw new Error()
      const data = await response.json()
      if (typeof data.ready !== 'boolean') throw new Error()
      setStatus(data)
    } catch { setStatus({ ready: false, error: offline }) }
  }
  useEffect(() => { void connect() }, [])
  useEffect(() => {
    if (!file) return
    const preview = URL.createObjectURL(file)
    setUrl(preview)
    return () => URL.revokeObjectURL(preview)
  }, [file])

  function select(clip?: File) {
    if (busy) return
    setResult(undefined)
    setError('')
    setUrl(undefined)
    setFile(undefined)
    setPreviewError(false)
    if (!clip) return
    if (!/\.mp4$/i.test(clip.name) || !clip.size || clip.size > 50 * 1024 ** 2) {
      setError('Select a nonempty MP4 file up to 50 MB.')
      return
    }
    setFile(clip)
  }

  async function analyze() {
    if (!file || !status?.ready || busy) return
    setBusy(true)
    setError('')
    setResult(undefined)
    try {
      const response = await fetch('/api/analyze', {
        method: 'POST', headers: { 'Content-Type': 'video/mp4' }, body: file, signal: AbortSignal.timeout(180000)
      })
      const data = await response.json()
      if (!response.ok) {
        setError(data.error || 'Could not analyze this clip.')
        if (response.status === 503) setStatus({ ready: false, error: data.error || offline })
      } else {
        setStatus({ ready: true, name: data.name, threshold: data.threshold })
        setResult(data)
      }
    } catch {
      setError('Analysis interrupted. Check the API and retry.')
      void connect()
    } finally { setBusy(false) }
  }

  return <section className="section band" id="demo">
    <div className="wrap">
      <Heading eyebrow="Interactive demo" title="Analyze a Video Clip">
        Upload a clip to score two-second windows at one-second intervals. The demo uses the highest score to decide whether to flag the clip.
      </Heading>
      <div className="demo panel grid gap-8 md:grid-cols-2">
        <div className="min-w-0">
          <input type="file" accept="video/mp4,.mp4" ref={input} hidden onChange={e => {
            select(e.target.files?.[0]); e.target.value = ''
          }} />
          {file ? <div className="selected">
            <div className="flex items-center gap-3 p-3">
              <FileVideo size={19} className="accent shrink-0" /><span className="truncate">{file.name}</span>
              <button className="ml-auto p-1" disabled={busy} aria-label="Remove video" onClick={() => select()}><X size={18} /></button>
            </div>
            {previewError ? <p className="p-6">This browser cannot preview the video. You can still try analysis.</p> :
              <video src={url} ref={video} controls playsInline preload="metadata" aria-label="Uploaded clip preview"
                onError={() => setPreviewError(true)} />}
          </div> :
            <button type="button" className={'drop ' + (drag ? 'drag' : '')} onClick={() => input.current?.click()}
              onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
              onDrop={e => { e.preventDefault(); setDrag(false); select(e.dataTransfer.files[0]) }}>
              <UploadCloud className="accent" size={38} strokeWidth={1.6} />
              <strong>Drop a video or <span className="accent">browse files</span></strong>
              <small>MP4 · up to 30 seconds · 50 MB · 1080p</small>
            </button>}
          <button className="button primary mt-4 w-full" disabled={!status?.ready || busy || !file} onClick={analyze}>
            {busy ? <><LoaderCircle className="animate-spin" size={19} />Analyzing…</> : <><ScanLine size={19} />Analyze clip</>}
          </button>
          {error && <p role="alert" className="error">{error}</p>}
        </div>
        <div className="analysis flex flex-col items-start">
          <div role="status" className="w-full">
            {!status ? <p>Checking local model…</p> : status.ready ? <>
              <div className="model-status"><i />{status.name}</div>
              <p>{status.name.includes('pilot') ? 'This pilot used the earlier splits with shared footage. Its scores differ from the official results.' :
                'This demo uses local weights. The checkpoint may differ from the published run.'}</p>
            </> : <>
              <h3>Inference unavailable</h3>
              <p>{status.error === offline ? 'Start the Python API to enable local analysis.' : status.error}</p>
              <div className="flex flex-wrap gap-5 mt-4">
                <button className="source inline-flex items-center gap-2" onClick={connect}><RefreshCw size={15} />Reconnect</button>
              </div>
              <details className="mt-4 text-sm">
                <summary className="source cursor-pointer">Local setup</summary>
                <p>Activate the project Python environment. From the repository root, run <code>python website/api/server.py</code> with a trained R3D-18 checkpoint in the data directory. See <code>website/README.md</code> for supported paths.</p>
              </details>
            </>}
          </div>
          <div className="report" aria-live="polite">
            {result ? <>
              <h3>{result.review ? 'Flagged for review' : 'Below review threshold'}</h3>
              <p>Peak model score <strong>{percentage(result.score)}</strong> · Threshold {percentage(result.threshold)}</p>
              <div className="gauge"><i style={{width: result.score * 100 + '%'}} /><span style={{left: result.threshold * 100 + '%'}} /></div>
              <button className="source" disabled={previewError} onClick={() => {
                if (video.current) { video.current.currentTime = result.start; video.current.focus() }
              }}>Peak window {result.start.toFixed(2)}–{result.end.toFixed(2)} s</button>
              <p>{result.windows} {result.windows === 1 ? 'window' : 'windows'} scored. Model confidence is uncalibrated. A flag never proves theft, and the model can miss incidents.</p>
            </> : status?.ready && <>
              <h3>{busy ? 'Scoring video windows…' : 'Analysis result'}</h3>
              <p>{busy ? 'This may take a moment on CPU.' : 'Run analysis to see the review decision, peak confidence score and time window.'}</p>
            </>}
          </div>
          <p className="privacy flex gap-2"><ShieldCheck size={17} className="shrink-0" />Only use footage you have permission to analyze. A person must review every flag.</p>
        </div>
      </div>
    </div>
  </section>
}
