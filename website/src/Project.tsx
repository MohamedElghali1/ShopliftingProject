import { ArrowRight, ArrowUp, BrainCircuit, Clapperboard, GalleryHorizontalEnd, Network, ScanEye } from 'lucide-react'
import { siPython, siPytorch, siNumpy, siOpencv, siJupyter, siScikitlearn } from 'simple-icons'
import { Brand, dataset, GithubIcon, Heading, repository, Reveal, Source } from './shared'

const steps = [
  { icon: Clapperboard, title: 'Video input', text: 'OpenCV reads a recorded video and divides it into two-second windows.' },
  { icon: GalleryHorizontalEnd, title: 'Frame sampling', text: 'Each window supplies 16 RGB frames, cropped to 112 × 112 pixels and normalized.' },
  { icon: Network, title: 'Feature extraction', text: 'R3D-18 learns visual patterns and how they change across frames.' },
  { icon: BrainCircuit, title: 'Classification', text: 'A linear layer compares two classes and produces a score for each window.' },
  { icon: ScanEye, title: 'Human review', text: 'The highest score determines whether the video crosses the review threshold.' }
]

export function Pipeline() {
  return <section className="section" id="how-it-works">
    <div className="wrap">
      <Heading eyebrow="Processing pipeline" title="How It Works" />
      <Reveal>
        <ol className="steps grid">
          {steps.map(({ icon: Icon, title, text }, i) => <li key={title} className="panel">
            <span className="step-number">0{i+1}</span>
            <Icon className="accent" size={32} strokeWidth={1.55} />
            <h3>{title}</h3><p>{text}</p>
            {i < steps.length - 1 && <ArrowRight className="step-arrow" size={24} />}
          </li>)}
        </ol>
      </Reveal>
    </div>
  </section>
}

function Architecture() {
  return <figure className="panel architecture">
    <ol className="diagram">
      <li>
        <div className="frames graphic" aria-hidden><i /><i /><i /><i /></div>
        <strong>16 frames</strong><small>3 × 16 × 112 × 112</small>
      </li>
      <li>
        <div className="blocks graphic" aria-hidden>{[1,2,3,4].map(i => <div key={i}><i /><i /><i /></div>)}</div>
        <strong>3D convolutions</strong><small>4 residual stages</small>
      </li>
      <li>
        <div className="features graphic" aria-hidden>{Array.from({length: 12}, (_,i) => <i key={i} />)}</div>
        <strong>Average pooling</strong><small>512 features</small>
      </li>
      <li>
        <div className="outputs graphic" aria-hidden><span>Normal</span><span>Shoplifting</span></div>
        <strong>Linear head</strong><small>2 class scores</small>
      </li>
    </ol>
    <figcaption>Each 3D filter spans a patch of the image and neighboring frames. This lets the model learn both appearance and motion. A sigmoid converts the difference between class scores into a single score for each window.</figcaption>
  </figure>
}

const splits = [
  ['Training',63,64,40], ['Validation',14,14,25], ['Test',13,14,25]
] as const

export function Model() {
  return <section className="section band" id="model">
    <div className="wrap">
      <Heading eyebrow="AI model" title="Inside R3D-18">
        A 3D residual network pretrained on Kinetics-400 and fine-tuned on the MNNIT Shoplifting Dataset.
      </Heading>
      <Architecture />
      <div className="training grid gap-5 lg:grid-cols-2">
        <article className="panel">
          <h3>Dataset &amp; splits</h3>
          <p>182 staged videos at 30 fps, with 90 normal and 92 shoplifting labels. The team kept overlapping footage together in 90 groups to prevent leakage across splits.</p>
          <div className="split-bar flex gap-1" aria-hidden>{splits.map(([name,n,s]) => <i key={name} style={{ flex: n+s }} />)}</div>
          <table>
            <thead><tr><th>Split</th><th>Normal</th><th>Shoplifting</th><th>Total</th><th>Groups</th></tr></thead>
            <tbody>{splits.map(([name,n,s,g]) => <tr key={name}><th scope="row">{name}</th><td>{n}</td><td>{s}</td><td>{n+s}</td><td>{g}</td></tr>)}</tbody>
          </table>
          <Source href={dataset}>MNNIT Shoplifting Dataset v1</Source>
        </article>
        <article className="panel">
          <h3>Two-stage training</h3>
          <p>Multiple instance learning (MIL) uses one label per video. Only the highest-scoring window contributes to the loss.</p>
          <h4>01 &nbsp; Frozen encoder</h4>
          <p>Train the classifier on cached features. Resize frames to 171 × 128, then apply a shared random crop and optional horizontal flip. Evaluation uses center crops.</p>
          <h4>02 &nbsp; Fine-tuning</h4>
          <p>Update layer4 at 0.0001 and the head at 0.001 with AdamW, weight decay 0.0001 and 8 videos per step. Validation F1 selected epoch 2 of 10.</p>
          <Source href={repository + '/blob/main/src/finetune.py'}>Training code</Source>
        </article>
      </div>
    </div>
  </section>
}

const contributors = [
  ['ME','MohamedElghali1','Evaluation, error analysis and model comparisons'],
  ['YA','Youssef Ashoor','Data preparation, MIL training and fine-tuning'],
  ['M7','moh715','UCF-Crime experiments and documentation']
]

export function Credits() {
  return <>
    <section className="section wrap credits">
      <Heading eyebrow="Technology" title="Built With" />
      <ul className="tech grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
        {[siPython,siPytorch,siOpencv,siNumpy,siScikitlearn,siJupyter].map(logo =>
          <li className="inline-flex items-center justify-center gap-3" key={logo.title}>
            <svg viewBox="0 0 24 24" width="30" height="30" fill={'#'+logo.hex} aria-hidden><path d={logo.path} /></svg>{logo.title}
          </li>)}
      </ul>
      <Heading eyebrow="Contributors" title="Project Team" />
      <ul className="team grid gap-5 md:grid-cols-3">{contributors.map(([initials,name,summary]) =>
        <li key={name} className="panel"><span aria-hidden>{initials}</span><h3>{name}</h3><p>{summary}</p></li>)}
      </ul>
    </section>
    <footer className="band">
      <div className="wrap">
        <div className="flex flex-wrap items-center justify-between gap-6">
          <Brand />
          <div className="flex items-center gap-6"><Source href={repository}><GithubIcon /> GitHub</Source>
            <a className="source inline-flex items-center gap-2" href="#overview">Back to top <ArrowUp size={16} /></a>
          </div>
        </div>
        <p>University AI project for video classification research. All flags require human review. The store preview is an AI-generated illustration.</p>
        <p><Source href={dataset}>MNNIT Shoplifting Dataset v1</Source> by Mohd. Aquib Ansari and Dushyant Kumar Singh, licensed under <Source href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</Source>.</p>
      </div>
    </footer>
  </>
}
