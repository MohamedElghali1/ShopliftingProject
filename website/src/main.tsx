import { createRoot } from 'react-dom/client'
import { lazy, Suspense } from 'react'
import { MotionConfig } from 'framer-motion'
import { Header, Overview } from './Overview'
import { Pipeline, Model, Credits } from './Project'
import { Demo } from './Demo'
import './style.css'

const Results = lazy(() => import('./Results'))

function App() {
  return <MotionConfig reducedMotion="user">
    <a className="skip" href="#main">Skip to content</a>
    <Header />
    <main id="main">
      <Overview />
      <Pipeline />
      <Model />
      <section className="section" id="results">
        <Suspense fallback={<div className="wrap min-h-[540px]" role="status">Loading results…</div>}>
          <Results />
        </Suspense>
      </section>
      <Demo />
    </main>
    <Credits />
  </MotionConfig>
}

createRoot(document.getElementById('root')!).render(<App />)
