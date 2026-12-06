import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  ArrowUp,
  Database,
  Layers,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Square,
  Wand2,
} from 'lucide-react'
import { Header } from '../components/Header'
import { SourceDrawer } from '../components/SourceDrawer'
import {
  ChatMessageView,
  RetrievalPending,
  useAutoScroll,
  useStreamingChat,
  type ChatMessage,
} from '../components/Chat'
import { useCodeLens } from '../lib/useCodelens'
import type { AskOptions, ChunkInfo, IndexResponse } from '../types'

const SAMPLE_QUESTIONS = [
  'How does Click handle type conversion for parameters?',
  'Where are commands parsed and invoked?',
  'How does the library register options on a command?',
]

const SAMPLE_SYMBOLS = ['ParamType', 'process_value', 'option', 'Command']

type Tab = 'ask' | 'find'

export default function Workspace() {
  const [params, setParams] = useSearchParams()
  const [repoUrl, setRepoUrl] = useState(params.get('repo') ?? '')
  const [repoState, setRepoState] = useState<'idle' | 'ready'>('idle')
  const [indexInfo, setIndexInfo] = useState<IndexResponse | null>(null)
  const [tab, setTab] = useState<Tab>('ask')

  // Ask tab state
  const [question, setQuestion] = useState('')
  const [options, setOptions] = useState<AskOptions>({
    retrieval_mode: 'hybrid',
    use_reranker: false,
  })
  const [showSettings, setShowSettings] = useState(false)

  // Find tab state
  const [symbol, setSymbol] = useState('')
  const [fuzzy, setFuzzy] = useState(true)
  const [findResults, setFindResults] = useState<ChunkInfo[] | null>(null)
  const [findBusy, setFindBusy] = useState(false)
  const [findError, setFindError] = useState<string | null>(null)

  const [activeSource, setActiveSource] = useState<ChunkInfo | null>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  const chat = useStreamingChat()
  const codelens = useCodeLens()

  const scrollRef = useAutoScroll([chat.messages])
  const busy = chat.busy

  // Re-check status whenever the repo URL changes (debounced)
  useEffect(() => {
    const trimmed = repoUrl.trim()
    if (!trimmed || !/github\.com\/[\w.-]+\/[\w.-]+/.test(trimmed)) return
    const t = setTimeout(() => {
      codelens
        .status(trimmed)
        .then((s) => {
          if (s.indexed) {
            setRepoState('ready')
            setIndexInfo({
              owner: s.owner,
              repo: s.repo,
              commit_sha: '—',
              files_indexed: 0,
              chunks_created: s.chunk_count,
              duration_seconds: 0,
              message: `${s.chunk_count} chunks already indexed.`,
            })
          }
        })
        .catch(() => {
          // status check is best-effort
        })
    }, 600)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [repoUrl])

  useEffect(() => {
    if (params.get('repo') !== repoUrl) return
    // keep URL in sync so the workspace can be shared
    const next = new URLSearchParams(params)
    if (repoUrl.trim()) next.set('repo', repoUrl.trim())
    setParams(next, { replace: true })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [repoUrl])

  const handleIndex = async () => {
    if (!repoUrl.trim()) return
    setFindResults(null)
    chat.reset()
    try {
      const result = await codelens.index(repoUrl.trim())
      setIndexInfo(result)
      setRepoState('ready')
    } catch (err) {
      chat.setMessages([
        {
          role: 'assistant',
          content: '',
          error:
            err instanceof Error
              ? `Could not index this repository: ${err.message}`
              : 'Could not index this repository.',
        },
      ])
    }
  }

  const handleAsk = async (q?: string) => {
    const text = (q ?? question).trim()
    if (!text || busy || !repoUrl.trim()) return
    setQuestion('')

    const userMsg: ChatMessage = { role: 'user', content: text }
    const placeholder: ChatMessage = { role: 'assistant', content: '', streaming: true }
    chat.setMessages((prev) => [...prev, userMsg, placeholder])
    chat.setBusy(true)
    chat.setPhase('Retrieving code…')

    let tokensStarted = false
    let phaseTimer: ReturnType<typeof setTimeout> | null = null
    const startPhase = (label: string) => {
      chat.setPhase(label)
    }

    try {
      phaseTimer = setTimeout(() => startPhase('Re-ranking candidates…'), 1200)
      const response = await codelens.ask(
        repoUrl.trim(),
        text,
        options,
        (token) => {
          if (!tokensStarted) {
            tokensStarted = true
            if (phaseTimer) clearTimeout(phaseTimer)
            chat.setPhase('')
          }
          chat.setMessages((prev) => {
            const next = [...prev]
            const last = next[next.length - 1]
            if (last && last.role === 'assistant') {
              next[next.length - 1] = { ...last, content: last.content + token }
            }
            return next
          })
        },
      )
      chat.updateLast({
        content: response.answer,
        response,
        streaming: false,
      })
    } catch (err) {
      chat.updateLast({
        content: '',
        streaming: false,
        error:
          err instanceof Error
            ? `Something went wrong: ${err.message}`
            : 'Something went wrong while answering.',
      })
    } finally {
      chat.setBusy(false)
      if (phaseTimer) clearTimeout(phaseTimer)
    }
  }

  const handleFind = async (sym?: string) => {
    const name = (sym ?? symbol).trim()
    if (!name || !repoUrl.trim()) return
    setSymbol(name)
    setFindBusy(true)
    setFindError(null)
    try {
      const res = await codelens.find(repoUrl.trim(), name, null, fuzzy)
      setFindResults(res.results)
    } catch (err) {
      setFindResults(null)
      setFindError(
        err instanceof Error && err.message.includes('404')
          ? `No definitions found for "${name}". Index the repo first, or check the name.`
          : `Could not search for "${name}": ${err instanceof Error ? err.message : 'unknown error'}`,
      )
    } finally {
      setFindBusy(false)
    }
  }

  const stopStream = () => {
    // Aborting fetch requires an AbortController per request; for demo/simple
    // use we simply mark streaming finished on the visible message.
    chat.setBusy(false)
    chat.updateLast({ streaming: false })
  }

  const modeLabel = useMemo(
    () => options.retrieval_mode ?? 'hybrid',
    [options.retrieval_mode],
  )

  return (
    <div className="h-screen flex flex-col bg-ink-950">
      <div className="border-b border-ink-800">
        <div className="max-w-7xl mx-auto px-6">
          <Header />
        </div>
      </div>

      <div className="flex-1 overflow-hidden max-w-7xl w-full mx-auto px-6 py-6 flex flex-col gap-6">
        {/* Repo bar */}
        <div className="flex flex-col sm:flex-row gap-3 sm:items-center">
          <div className="flex-1 flex items-center gap-2">
            <div className="relative flex-1">
              <Database className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-ink-400" />
              <input
                value={repoUrl}
                onChange={(e) => {
                  setRepoUrl(e.target.value)
                  setRepoState('idle')
                  setIndexInfo(null)
                }}
                onKeyDown={(e) => e.key === 'Enter' && handleIndex()}
                placeholder="https://github.com/owner/repo"
                className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-ink-850 border border-ink-700 text-sm text-ink-100 placeholder:text-ink-400 outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-500/25 transition"
              />
            </div>
            <button
              onClick={handleIndex}
              disabled={codelens.indexing || !repoUrl.trim()}
              className="flex items-center gap-2 px-4 py-2.5 rounded-lg bg-brand-500 text-ink-950 text-sm font-semibold hover:bg-brand-400 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {codelens.indexing ? (
                <>
                  <span className="w-3.5 h-3.5 border-2 border-ink-950/30 border-t-ink-950 rounded-full animate-spin" />
                  Indexing…
                </>
              ) : (
                <>
                  <Wand2 className="w-4 h-4" />
                  {repoState === 'ready' ? 'Re-index' : 'Index repo'}
                </>
              )}
            </button>
          </div>

          {repoState === 'ready' && indexInfo && (
            <div className="flex items-center gap-3 text-xs text-ink-300 font-mono animate-fade-up">
              <span className="flex items-center gap-1.5 text-accent-400">
                <span className="w-1.5 h-1.5 rounded-full bg-accent-400" />
                indexed
              </span>
              {indexInfo.chunks_created > 0 && <span>{indexInfo.chunks_created} chunks</span>}
              {indexInfo.commit_sha !== '—' && <span>{indexInfo.commit_sha.slice(0, 7)}</span>}
            </div>
          )}
        </div>

        {/* Tabs */}
        <div className="flex items-center gap-1 border-b border-ink-800">
          {(
            [
              { id: 'ask', label: 'Ask the codebase', icon: Layers },
              { id: 'find', label: 'Find a symbol', icon: Search },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 -mb-px transition-colors ${
                tab === t.id
                  ? 'border-brand-400 text-ink-100'
                  : 'border-transparent text-ink-400 hover:text-ink-200'
              }`}
            >
              <t.icon className="w-4 h-4" />
              {t.label}
            </button>
          ))}
        </div>

        {tab === 'ask' ? (
          <div className="flex-1 flex flex-col min-h-0">
            {/* Messages */}
            <div ref={scrollRef} className="flex-1 overflow-y-auto pr-1">
              {chat.messages.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-center px-4">
                  <Layers className="w-10 h-10 text-ink-700" />
                  <h2 className="mt-4 text-lg font-semibold text-ink-200">
                    {repoState === 'ready' ? 'Ask anything about this codebase' : 'Start by indexing a repository'}
                  </h2>
                  <p className="mt-2 text-sm text-ink-400 max-w-md">
                    {repoState === 'ready'
                      ? 'Answers quote exact file:line evidence from the real source code.'
                      : 'Paste a GitHub URL above and press Index repo. Answers quote exact file:line evidence from the real source code.'}
                  </p>
                  {repoState === 'ready' && (
                    <div className="mt-8 flex flex-wrap justify-center gap-2">
                      {SAMPLE_QUESTIONS.map((q) => (
                        <button
                          key={q}
                          onClick={() => handleAsk(q)}
                          className="text-xs px-3.5 py-2 rounded-full border border-ink-700 bg-ink-850 text-ink-300 hover:border-brand-500/50 hover:text-ink-100 transition-colors"
                        >
                          {q}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="space-y-6 pb-4">
                  {chat.messages.map((m, i) => (
                    <div key={i}>
                      {chat.phase && i === chat.messages.length - 1 && m.streaming && !m.content && (
                        <div className="pl-11 mb-2">
                          <RetrievalPending phase={chat.phase} />
                        </div>
                      )}
                      <ChatMessageView message={m} onOpenSource={setActiveSource} />
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Composer */}
            <div className="pt-4">
              <div className="relative rounded-xl border border-ink-700 bg-ink-850 focus-within:border-brand-500 focus-within:ring-2 focus-within:ring-brand-500/25 transition">
                <textarea
                  ref={inputRef}
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault()
                      handleAsk()
                    }
                  }}
                  rows={1}
                  placeholder={
                    repoState === 'ready'
                      ? 'Ask a question about this codebase…'
                      : 'Index a repository first, then ask anything about it'
                  }
                  disabled={repoState !== 'ready'}
                  className="w-full bg-transparent px-4 pt-3.5 pb-12 text-sm text-ink-100 placeholder:text-ink-400 outline-none resize-none disabled:opacity-50 min-h-[3.25rem] max-h-40"
                />
                <div className="absolute bottom-2.5 left-3 right-2.5 flex items-center justify-between">
                  <button
                    onClick={() => setShowSettings((s) => !s)}
                    className={`flex items-center gap-1.5 text-xs font-mono px-2 py-1 rounded-md transition-colors ${
                      showSettings ? 'text-brand-300 bg-brand-500/10' : 'text-ink-400 hover:text-ink-200'
                    }`}
                  >
                    <SlidersHorizontal className="w-3.5 h-3.5" />
                    {modeLabel}
                    {options.use_reranker ? ' + rerank' : ''}
                  </button>
                  <div className="flex items-center gap-2">
                    {chat.messages.length > 0 && !busy && (
                      <button
                        onClick={() => chat.reset()}
                        className="p-2 rounded-lg text-ink-400 hover:text-ink-100 hover:bg-ink-800 transition-colors"
                        aria-label="Clear conversation"
                      >
                        <RotateCcw className="w-4 h-4" />
                      </button>
                    )}
                    {busy ? (
                      <button
                        onClick={stopStream}
                        className="p-2.5 rounded-lg bg-ink-700 text-ink-100 hover:bg-ink-600 transition-colors"
                        aria-label="Stop generating"
                      >
                        <Square className="w-4 h-4" />
                      </button>
                    ) : (
                      <button
                        onClick={() => handleAsk()}
                        disabled={!question.trim() || repoState !== 'ready'}
                        className="p-2.5 rounded-lg bg-brand-500 text-ink-950 hover:bg-brand-400 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
                        aria-label="Send question"
                      >
                        <ArrowUp className="w-4 h-4" />
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {showSettings && (
                <div className="mt-3 grid sm:grid-cols-3 gap-4 rounded-xl border border-ink-700 bg-ink-900 p-4 animate-fade-up">
                  <div>
                    <p className="text-xs font-medium text-ink-300 mb-2">Retrieval mode</p>
                    <div className="flex gap-1.5">
                      {(['hybrid', 'vector', 'bm25'] as const).map((m) => (
                        <button
                          key={m}
                          onClick={() => setOptions((o) => ({ ...o, retrieval_mode: m }))}
                          className={`px-2.5 py-1 rounded-md text-xs font-mono transition-colors ${
                            modeLabel === m
                              ? 'bg-brand-500/20 text-brand-300 border border-brand-500/40'
                              : 'text-ink-400 border border-ink-700 hover:text-ink-200'
                          }`}
                        >
                          {m}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <p className="text-xs font-medium text-ink-300 mb-2">Cross-encoder re-rank</p>
                    <button
                      onClick={() => setOptions((o) => ({ ...o, use_reranker: !o.use_reranker }))}
                      className={`relative w-11 h-6 rounded-full transition-colors ${
                        options.use_reranker ? 'bg-brand-500' : 'bg-ink-700'
                      }`}
                      aria-label="Toggle re-ranking"
                    >
                      <span
                        className={`absolute top-0.5 w-5 h-5 rounded-full bg-ink-100 transition-transform ${
                          options.use_reranker ? 'translate-x-[22px]' : 'translate-x-0.5'
                        }`}
                      />
                    </button>
                  </div>
                  <p className="text-xs text-ink-400 leading-relaxed self-center">
                    Hybrid fuses vector + BM25 via RRF. Re-ranking rescores the top 20 candidates
                    with a cross-encoder for higher precision.
                  </p>
                </div>
              )}
            </div>
          </div>
        ) : (
          /* ── Find tab ── */
          <div className="flex-1 flex flex-col min-h-0 gap-6">
            <div className="flex flex-col sm:flex-row gap-3">
              <div className="relative flex-1">
                <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-ink-400" />
                <input
                  value={symbol}
                  onChange={(e) => setSymbol(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleFind()}
                  placeholder="Function, class, or method name — e.g. ParamType"
                  disabled={repoState !== 'ready'}
                  className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-ink-850 border border-ink-700 text-sm text-ink-100 placeholder:text-ink-400 outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-500/25 transition disabled:opacity-50"
                />
              </div>
              <button
                onClick={() => handleFind()}
                disabled={findBusy || !symbol.trim() || repoState !== 'ready'}
                className="px-5 py-2.5 rounded-lg bg-brand-500 text-ink-950 text-sm font-semibold hover:bg-brand-400 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {findBusy ? 'Searching…' : 'Find definition'}
              </button>
            </div>
            <label className="flex items-center gap-2 text-xs text-ink-400">
              <input
                type="checkbox"
                checked={fuzzy}
                onChange={(e) => setFuzzy(e.target.checked)}
                className="accent-brand-500"
              />
              Fuzzy matching (include substring hits like "parse" → "parse_args")
            </label>

            {repoState !== 'ready' && (
              <p className="text-sm text-ink-400">Index a repository first to search its symbols.</p>
            )}

            {findError && (
              <div className="rounded-lg border border-error-400/30 bg-error-400/10 px-4 py-3 text-sm text-ink-100">
                {findError}
              </div>
            )}

            <div className="flex-1 overflow-y-auto space-y-4 pr-1">
              {findResults?.map((r, i) => (
                <div
                  key={r.chunk_id}
                  className="rounded-xl border border-ink-700 bg-ink-850 p-5 animate-fade-up"
                  style={{ animationDelay: `${i * 50}ms` }}
                >
                  <div className="flex items-start justify-between gap-4 mb-3">
                    <div>
                      <p className="font-mono text-sm text-ink-100">
                        <span className="text-brand-300 font-semibold">{r.symbol_name}</span>
                        {r.symbol_type && <span className="text-ink-400"> · {r.symbol_type}</span>}
                        {r.parent_class && <span className="text-ink-400"> in {r.parent_class}</span>}
                      </p>
                      <button
                        onClick={() => setActiveSource(r)}
                        className="mt-1 text-xs font-mono text-brand-300 hover:text-brand-200 transition-colors"
                      >
                        {r.citation}
                      </button>
                    </div>
                    <span className="text-xs font-mono text-ink-400">
                      score {r.score.toFixed(3)}
                    </span>
                  </div>
                  <pre className="text-[12.5px] font-mono leading-relaxed text-ink-300 overflow-x-auto bg-ink-900 border border-ink-700/60 rounded-lg p-3 max-h-56 overflow-y-auto">
                    {r.content}
                  </pre>
                </div>
              ))}
              {findResults && findResults.length === 0 && !findError && (
                <p className="text-sm text-ink-400">No matching definitions found.</p>
              )}
            </div>

            {repoState === 'ready' && !findResults && !findBusy && (
              <div className="flex flex-wrap gap-2">
                <span className="text-xs text-ink-400 self-center">Try:</span>
                {SAMPLE_SYMBOLS.map((s) => (
                  <button
                    key={s}
                    onClick={() => handleFind(s)}
                    className="text-xs font-mono px-2.5 py-1.5 rounded-full border border-ink-700 bg-ink-850 text-ink-300 hover:border-brand-500/50 hover:text-ink-100 transition-colors"
                  >
                    {s}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      <SourceDrawer source={activeSource} onClose={() => setActiveSource(null)} />
    </div>
  )
}
