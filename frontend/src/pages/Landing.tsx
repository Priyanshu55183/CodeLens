import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  ArrowRight,
  Binary,
  Boxes,
  Braces,
  ChevronRight,
  Cpu,
  FileSearch,
  GitBranch,
  Layers,
  MessageSquareCode,
  Network,
  Quote,
  ShieldCheck,
  Sparkles,
  Terminal,
  Zap,
} from 'lucide-react'
import { Header } from '../components/Header'

const PIPELINE_STEPS = [
  {
    icon: GitBranch,
    title: 'Index',
    description:
      'Tree-sitter parses every file into an AST and splits code at function and class boundaries — never mid-logic.',
    detail: 'Tree-sitter → AST chunks',
  },
  {
    icon: Network,
    title: 'Search',
    description:
      'Your question runs through hybrid retrieval: dense vector embeddings fused with BM25 keyword matching via Reciprocal Rank Fusion.',
    detail: 'ChromaDB + BM25 → RRF',
  },
  {
    icon: Layers,
    title: 'Re-rank',
    description:
      'A cross-encoder jointly re-scores the top 20 candidates and promotes only the 5 most relevant snippets.',
    detail: 'Cross-encoder MiniLM',
  },
  {
    icon: MessageSquareCode,
    title: 'Answer',
    description:
      'The LLM answers strictly from retrieved code, quoting [file:line] evidence for every claim — or admits it does not know.',
    detail: 'Grounded LLM + citations',
  },
]

const FEATURES = [
  {
    icon: Quote,
    title: 'Exact citations, every claim',
    description:
      'Every answer quotes real source with file:line references. Click a citation to open the snippet and verify it yourself.',
  },
  {
    icon: ShieldCheck,
    title: 'Zero-hallucination policy',
    description:
      'The system prompt forbids guessing. If the code does not contain the answer, CodeLens says so instead of inventing one.',
  },
  {
    icon: FileSearch,
    title: 'Symbol finder',
    description:
      'Jump straight to any function, class, or method definition — fuzzy or exact — without burning a single LLM token.',
  },
  {
    icon: Zap,
    title: 'Token streaming',
    description:
      'Answers stream in over Server-Sent Events as the model writes them, with retrieval running in parallel.',
  },
]

const STACK = [
  { icon: Binary, name: 'Tree-sitter', role: 'AST-aware chunking' },
  { icon: Boxes, name: 'ChromaDB', role: 'Vector store' },
  { icon: Braces, name: 'BM25 + RRF', role: 'Hybrid fusion' },
  { icon: Layers, name: 'Cross-Encoder', role: 'Re-ranking' },
  { icon: Cpu, name: 'OpenAI · Claude · Gemini', role: 'Multi-provider LLM' },
  { icon: Terminal, name: 'FastAPI + SSE', role: 'REST + streaming' },
]

export default function Landing() {
  const navigate = useNavigate()
  const [repoUrl, setRepoUrl] = useState('')

  const openWorkspace = () => {
    navigate(repoUrl.trim() ? `/workspace?repo=${encodeURIComponent(repoUrl.trim())}` : '/workspace')
  }

  return (
    <div className="min-h-screen bg-ink-950">
      <Header />

      {/* Hero */}
      <section className="relative overflow-hidden">
        <div
          aria-hidden
          className="absolute inset-0 pointer-events-none"
          style={{
            background:
              'radial-gradient(600px 300px at 50% 0%, rgba(14,165,233,0.14), transparent 70%)',
          }}
        />
        <div className="relative max-w-6xl mx-auto px-6 pt-20 pb-24 text-center">
          <div className="inline-flex items-center gap-2 text-xs font-medium text-brand-300 border border-brand-500/30 bg-brand-500/10 rounded-full px-3.5 py-1.5 mb-8 animate-fade-up">
            <Sparkles className="w-3.5 h-3.5" />
            Accuracy-first codebase Q&A agent
          </div>
          <h1
            className="text-4xl sm:text-6xl font-bold tracking-tight leading-[1.15] max-w-3xl mx-auto animate-fade-up"
            style={{ animationDelay: '60ms' }}
          >
            Talk to any GitHub codebase.
            <span className="block bg-gradient-to-r from-brand-300 via-brand-400 to-accent-400 bg-clip-text text-transparent">
              Zero hallucinations.
            </span>
          </h1>
          <p
            className="mt-6 text-lg text-ink-300 max-w-2xl mx-auto leading-relaxed animate-fade-up"
            style={{ animationDelay: '120ms' }}
          >
            CodeLens reads real source code, finds the exact functions that matter, and answers
            with line-by-line evidence. If the code does not contain the answer, it tells you
            honestly.
          </p>

          <div
            className="mt-10 max-w-xl mx-auto flex flex-col sm:flex-row gap-3 animate-fade-up"
            style={{ animationDelay: '180ms' }}
          >
            <input
              value={repoUrl}
              onChange={(e) => setRepoUrl(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && openWorkspace()}
              placeholder="https://github.com/owner/repo"
              className="flex-1 px-4 py-3 rounded-lg bg-ink-850 border border-ink-700 text-ink-100 placeholder:text-ink-400 outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-500/25 transition"
            />
            <button
              onClick={openWorkspace}
              className="flex items-center justify-center gap-2 px-6 py-3 rounded-lg bg-brand-500 text-ink-950 font-semibold hover:bg-brand-400 transition-colors"
            >
              Ask this repo
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          {/* Terminal preview */}
          <div
            className="mt-16 max-w-2xl mx-auto text-left rounded-xl border border-ink-700 bg-ink-900 shadow-2xl shadow-black/40 overflow-hidden animate-fade-up"
            style={{ animationDelay: '240ms' }}
          >
            <div className="flex items-center gap-1.5 px-4 py-3 border-b border-ink-800">
              <span className="w-3 h-3 rounded-full bg-error-400/70" />
              <span className="w-3 h-3 rounded-full bg-warn-400/70" />
              <span className="w-3 h-3 rounded-full bg-accent-400/70" />
              <span className="ml-3 text-xs text-ink-400 font-mono">codelens</span>
            </div>
            <div className="p-5 font-mono text-[13px] leading-loose">
              <p>
                <span className="text-accent-400">$</span>{' '}
                <span className="text-ink-200">codelens index</span>{' '}
                <span className="text-ink-300">https://github.com/pallets/click</span>
              </p>
              <p className="text-ink-400">
                ✓ 47 files · 312 chunks · indexed in 38.2s
              </p>
              <p className="mt-3">
                <span className="text-accent-400">$</span>{' '}
                <span className="text-ink-200">codelens ask</span>{' '}
                <span className="text-ink-300">
                  "How does Click handle type conversion?"
                </span>
              </p>
              <p className="text-ink-200">
                Click converts parameter types in{' '}
                <span className="text-brand-300">process_value</span> →{' '}
                <span className="text-brand-300">type_cast_value</span> →{' '}
                <span className="text-brand-300">ParamType.convert</span>
                <span className="text-ink-400">
                  {' '}
                  [src/click/core/parameters.py:402-438]
                </span>
                <span className="inline-block w-2 h-4 bg-brand-400 align-text-bottom ml-1 animate-pulse" />
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Pipeline */}
      <section className="border-t border-ink-800 bg-ink-900/40">
        <div className="max-w-6xl mx-auto px-6 py-20">
          <h2 className="text-2xl sm:text-3xl font-bold text-center tracking-tight">
            How it works — in four steps
          </h2>
          <p className="mt-3 text-ink-300 text-center max-w-xl mx-auto">
            Retrieval is engineered for precision before generation even starts.
          </p>
          <div className="mt-14 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
            {PIPELINE_STEPS.map((step, i) => (
              <div
                key={step.title}
                className="group relative rounded-xl border border-ink-700 bg-ink-850 p-6 hover:border-brand-500/50 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <div className="w-11 h-11 rounded-lg bg-brand-500/10 border border-brand-500/20 flex items-center justify-center">
                    <step.icon className="w-5 h-5 text-brand-400" />
                  </div>
                  <span className="text-4xl font-bold text-ink-800 group-hover:text-ink-700 transition-colors">
                    {String(i + 1).padStart(2, '0')}
                  </span>
                </div>
                <h3 className="mt-5 font-semibold text-ink-100">{step.title}</h3>
                <p className="mt-2 text-sm text-ink-300 leading-relaxed">{step.description}</p>
                <p className="mt-4 text-xs font-mono text-brand-300/80">{step.detail}</p>
                {i < PIPELINE_STEPS.length - 1 && (
                  <ChevronRight className="hidden lg:block absolute -right-4 top-1/2 -translate-y-1/2 w-5 h-5 text-ink-600" />
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="border-t border-ink-800">
        <div className="max-w-6xl mx-auto px-6 py-20">
          <h2 className="text-2xl sm:text-3xl font-bold text-center tracking-tight">
            Built to be trusted, not just fast
          </h2>
          <div className="mt-14 grid gap-6 sm:grid-cols-2">
            {FEATURES.map((f) => (
              <div
                key={f.title}
                className="flex gap-5 rounded-xl border border-ink-700 bg-ink-850 p-6 hover:border-ink-600 transition-colors"
              >
                <div className="shrink-0 w-10 h-10 rounded-lg bg-accent-500/10 border border-accent-500/20 flex items-center justify-center">
                  <f.icon className="w-5 h-5 text-accent-400" />
                </div>
                <div>
                  <h3 className="font-semibold text-ink-100">{f.title}</h3>
                  <p className="mt-1.5 text-sm text-ink-300 leading-relaxed">{f.description}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Stack */}
      <section className="border-t border-ink-800 bg-ink-900/40">
        <div className="max-w-6xl mx-auto px-6 py-16">
          <h2 className="text-xl font-bold text-center tracking-tight">Under the hood</h2>
          <div className="mt-10 grid gap-4 grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
            {STACK.map((s) => (
              <div
                key={s.name}
                className="rounded-lg border border-ink-700 bg-ink-850 p-4 text-center hover:border-brand-500/40 transition-colors"
              >
                <s.icon className="w-5 h-5 text-brand-400 mx-auto" />
                <p className="mt-3 text-sm font-medium text-ink-100 leading-snug">{s.name}</p>
                <p className="mt-1 text-xs text-ink-400">{s.role}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="border-t border-ink-800">
        <div className="max-w-6xl mx-auto px-6 py-20 text-center">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">
            Stop grepping. Start asking.
          </h2>
          <p className="mt-3 text-ink-300">
            Paste a repo URL and get a grounded answer in seconds.
          </p>
          <button
            onClick={() => navigate('/workspace')}
            className="mt-8 inline-flex items-center gap-2 px-7 py-3.5 rounded-lg bg-brand-500 text-ink-950 font-semibold hover:bg-brand-400 transition-colors"
          >
            Open the workspace
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </section>

      <footer className="border-t border-ink-800">
        <div className="max-w-6xl mx-auto px-6 py-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-sm text-ink-400">
          <p>CodeLens — accuracy-first codebase Q&A.</p>
          <p>208 tests passing · MIT License</p>
        </div>
      </footer>
    </div>
  )
}
