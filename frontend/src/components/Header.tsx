import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Github as GithubMark, Hexagon, LayoutDashboard, Radio } from 'lucide-react'
import { useBackendStatus, type BackendMode } from '../lib/useCodelens'

export function Logo({ size = 'md' }: { size?: 'md' | 'lg' }) {
  return (
    <Link to="/" className="flex items-center gap-2.5 group">
      <div className="relative flex items-center justify-center">
        <Hexagon
          className={`text-brand-400 transition-transform duration-300 group-hover:rotate-90 ${
            size === 'lg' ? 'w-9 h-9' : 'w-7 h-7'
          }`}
          strokeWidth={1.6}
        />
        <div
          className={`absolute rounded-full bg-brand-400 ${
            size === 'lg' ? 'w-2 h-2' : 'w-1.5 h-1.5'
          }`}
        />
      </div>
      <span
        className={`font-bold tracking-tight text-ink-100 ${
          size === 'lg' ? 'text-2xl' : 'text-lg'
        }`}
      >
        Code<span className="text-brand-400">Lens</span>
      </span>
    </Link>
  )
}

export function Header() {
  const mode = useBackendStatus()
  const [scrolled, setScrolled] = useState(false)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    <header
      className={`sticky top-0 z-40 transition-colors duration-300 ${
        scrolled ? 'bg-ink-950/85 backdrop-blur-md border-b border-ink-800' : 'bg-transparent'
      }`}
    >
      <div className="max-w-6xl mx-auto px-6 h-16 flex items-center justify-between">
        <Logo />
        <nav className="flex items-center gap-6">
          <ModeBadge mode={mode} />
          <a
            href="https://github.com/Priyanshu55183/CodeLens"
            target="_blank"
            rel="noreferrer"
            className="hidden sm:flex items-center gap-1.5 text-sm text-ink-300 hover:text-ink-100 transition-colors"
          >
            <GithubMark className="w-4 h-4" />
            Source
          </a>
          <Link
            to="/workspace"
            className="flex items-center gap-2 text-sm font-medium px-4 py-2 rounded-lg bg-brand-500 text-ink-950 hover:bg-brand-400 transition-colors"
          >
            <LayoutDashboard className="w-4 h-4" />
            Open Workspace
          </Link>
        </nav>
      </div>
    </header>
  )
}

export function ModeBadge({ mode }: { mode: BackendMode }) {
  const isDemo = mode === 'demo'
  return (
    <div
      className="hidden md:flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full border"
      title={
        isDemo
          ? 'Python backend not detected — showing captured demo responses. Run `codelens serve` for live answers.'
          : 'Connected to the CodeLens FastAPI backend.'
      }
    >
      <Radio
        className={`w-3.5 h-3.5 ${isDemo ? 'text-warn-400' : 'text-accent-400'}`}
      />
      <span className={isDemo ? 'text-warn-400' : 'text-accent-400'}>
        {isDemo ? 'Demo mode' : 'Live backend'}
      </span>
    </div>
  )
}
