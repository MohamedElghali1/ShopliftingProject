import { motion } from 'framer-motion'
import type { ReactNode } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { siGithub } from 'simple-icons'

export const repository = 'https://github.com/MohamedElghali1/ShopliftingProject'
export const dataset = 'https://data.mendeley.com/datasets/r3yjf35hzr/1'

export function Brand() {
  return <a className="brand inline-flex items-center gap-3" href="#overview">
    <img width="38" height="38" src="/mark.svg" alt="" />
    Shoplifting Detection System
  </a>
}

export function GithubIcon() {
  return <svg width="19" height="19" viewBox="0 0 24 24" fill="currentColor" aria-hidden><path d={siGithub.path} /></svg>
}

export function Source({ href, children }: { href: string, children: ReactNode }) {
  return <a className="source inline-flex items-center gap-1" href={href} target="_blank" rel="noreferrer">
    {children}<ArrowUpRight size={15} aria-hidden />
  </a>
}

export function Heading({ eyebrow, title, children }: { eyebrow: string, title: string, children?: ReactNode }) {
  return <div className="heading mx-auto text-center">
    <div className="kicker">{eyebrow}</div>
    <h2>{title}</h2>
    {children && <p>{children}</p>}
  </div>
}

export function Reveal({ children, className = '' }: { children: ReactNode, className?: string }) {
  return <motion.div className={className} initial={{ y: 14 }} whileInView={{ y: 0 }}
    viewport={{ once: true, margin: '0px 0px -30px' }} transition={{ duration: .5, ease: 'easeOut' }}>
    {children}
  </motion.div>
}
