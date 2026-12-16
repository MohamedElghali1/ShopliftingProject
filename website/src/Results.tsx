import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Heading, repository, Source } from './shared'

// Published counts in docs/test_results.md and docs/model_comparison.md.
// Rows are actual labels, columns are predictions. Accuracy is derived from counts.
const reports = [
  { name: 'Test', tn: 13, fp: 0, fn: 4, tp: 10, auc: .879, source: 'test_results',
    note: 'The model flagged 10 of 14 positive videos and none of the 13 normal videos. Four positive videos went unflagged.' },
  { name: 'Validation', tn: 13, fp: 1, fn: 1, tp: 13, auc: .913, source: 'error_analysis',
    note: 'One false alarm and one missed video. The team used this split to select the checkpoint and threshold, so these scores may be optimistic.' },
  { name: 'UCF-Crime', tn: 29, fp: 3, fn: 6, tp: 4, auc: .875, source: 'model_comparison',
    note: 'On held-out CCTV footage the official model flagged 4 of 10 positive videos. A separate model trained with UCF-Crime flagged 8 of 10, with 3 false alarms for each model.' },
]

const percent = (value: number) => Number((value * 100).toFixed(1)) + '%'

export default function Results() {
  const [selected, setSelected] = useState(0)
  const { name, tn, fp, fn, tp, auc, note, source } = reports[selected]
  const count = tn + fp + fn + tp
  const metrics = [
    { metric: 'Accuracy', value: (tn + tp) / count, detail: 'Share of videos classified correctly' },
    { metric: 'Precision', value: tp / (tp + fp), detail: 'Positive labels among flagged videos' },
    { metric: 'Recall', value: tp / (tp + fn), detail: 'Share of positive videos flagged' },
    { metric: 'F1-score', value: 2 * tp / (2 * tp + fp + fn), detail: 'Harmonic mean of precision and recall' },
  ]
  return <div className="wrap">
    <Heading eyebrow="Official model" title="Evaluation Results">
      The team selected fine-tuned R3D-18 on validation and used a 70.2% review threshold for the final MNNIT test.
    </Heading>
    <div className="tabs flex justify-center" role="group" aria-label="Evaluation split">
      {reports.map((report,i) => <button key={report.name} aria-pressed={selected === i} onClick={() => setSelected(i)}>{report.name}</button>)}
    </div>
    <div className="results grid gap-5 lg:grid-cols-[1.2fr_1fr]">
      <article className="panel min-w-0">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3>{selected < 2 ? 'MNNIT ' + name.toLowerCase() : 'UCF-Crime holdout'}</h3>
          <span className="mono">{count} videos</span>
        </div>
        <div className="chart" aria-label="Classification scores">
          <ResponsiveContainer minWidth={0} width="100%" height={218}>
            <BarChart data={metrics} layout="vertical" margin={{ left: 0, right: 58, top: 4, bottom: 4 }}>
              <defs>
                <linearGradient id="metric" x1="0" x2="1" y1="0" y2="0"><stop stopColor="#2169f7" /><stop offset="1" stopColor="#2cd7fb" /></linearGradient>
              </defs>
              <CartesianGrid horizontal={false} stroke="#213043" strokeDasharray="3 5" />
              <XAxis type="number" domain={[0,1]} ticks={[0,.25,.5,.75,1]} hide />
              <YAxis type="category" dataKey="metric" width={79} axisLine={false} tickLine={false} tick={{ fill:'#c3d1e5',fontSize:13 }} />
              <Tooltip cursor={false} isAnimationActive={false} content={({payload}) => {
                const entry = payload?.[0]?.payload
                return entry && <div className="tip">{entry.detail}</div>
              }} />
              <Bar dataKey="value" fill="url(#metric)" radius={5} barSize={17} isAnimationActive={false}>
                <LabelList dataKey="value" position="right" offset={9} formatter={v => percent(Number(v))} fill="white" fontSize={13} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="sr-only">{metrics.map(m => m.metric + ' ' + percent(m.value)).join(', ')}</p>
        </div>
        <p>ROC-AUC <strong className="accent">{auc.toFixed(3)}</strong></p>
      </article>
      <article className="panel">
        <h3>Confusion matrix</h3>
        <table className="matrix">
          <thead><tr><th>Actual label</th><th>Unflagged</th><th>Flagged</th></tr></thead>
          <tbody>
            <tr><th scope="row">Normal</th><td>{tn}</td><td>{fp}</td></tr>
            <tr><th scope="row">Shoplifting</th><td>{fn}</td><td>{tp}</td></tr>
          </tbody>
        </table>
        <p>{tn + tp} of {count} videos classified correctly</p>
      </article>
    </div>
    <div className="results-note">
      <p aria-live="polite">{note}</p>
      <Source href={repository + '/blob/main/docs/' + source + '.md'}>View report</Source>
    </div>
    <p className="limitations">MNNIT clips were staged in one lab, and people and scenes recur across splits. These small samples cannot establish real-world reliability. The official run has no published per-epoch loss or accuracy curves.</p>
  </div>
}
