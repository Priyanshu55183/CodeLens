import { useEffect, useRef, useState } from 'react'
import { Bot, Search, User, AlertTriangle } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import type { AskResponse, ChunkInfo } from '../types'

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  response?: AskResponse
  error?: string
  streaming?: boolean
}

/** Parses trailing [file:line] citations out of markdown text. */
export function parseCitations(text: string): { text: string; citations: string[] } {
  const re = /\[([^\[\]]+\.py|[^\[\]]+\.ts|[^\[\]]+\.js|[^\[\]]+\.go|[^\[\]]+\.rs):(\d+)(?:-(\d+))?\]/g
  const citations: string[] = []
  let match: RegExpExecArray | null
  while ((match = re.exec(text)) !== null) {
    if (!citations.includes(match[0])) citations.push(match[0])
  }
  return { text, citations }
}

interface MessageProps {
  message: ChatMessage
  onOpenSource: (s: ChunkInfo) => void
}

export function ChatMessageView({ message, onOpenSource }: MessageProps) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end gap-3 animate-fade-up">
        <div className="max-w-[80%] rounded-2xl rounded-tr-sm bg-brand-500/15 border border-brand-500/30 px-4 py-3">
          <p className="text-sm text-ink-100 leading-relaxed whitespace-pre-wrap">{message.content}</p>
        </div>
        <div className="shrink-0 w-8 h-8 rounded-full bg-ink-700 flex items-center justify-center">
          <User className="w-4 h-4 text-ink-200" />
        </div>
      </div>
    )
  }

  return (
    <div className="flex gap-3 animate-fade-up">
      <div className="shrink-0 w-8 h-8 rounded-full bg-brand-500/15 border border-brand-500/30 flex items-center justify-center">
        <Bot className="w-4 h-4 text-brand-400" />
      </div>
      <div className="min-w-0 max-w-[85%] flex flex-col gap-3">
        {message.error ? (
          <div className="flex items-start gap-2 rounded-xl border border-error-400/30 bg-error-400/10 px-4 py-3">
            <AlertTriangle className="w-4 h-4 text-error-400 shrink-0 mt-0.5" />
            <p className="text-sm text-ink-100 leading-relaxed">{message.error}</p>
          </div>
        ) : (
          <div className="rounded-2xl rounded-tl-sm bg-ink-850 border border-ink-700 px-4 py-3">
            <div
              className={`prose-sm text-ink-100 leading-relaxed [&_p]:my-2 [&_h3]:mt-4 [&_h3]:mb-1 [&_h3]:font-semibold [&_code]:bg-ink-800 [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:rounded [&_code]:text-[12.5px] [&_code]:font-mono [&_code]:text-brand-300 [&_pre]:my-3 [&_pre]:bg-ink-900 [&_pre]:border [&_pre]:border-ink-700 [&_pre]:rounded-lg [&_pre]:p-3 [&_pre]:overflow-x-auto [&_pre_code]:bg-transparent [&_pre_code]:p-0 [&_li]:ml-4 [&_li]:list-disc [&_strong]:text-ink-100 ${
                message.streaming ? 'streaming-caret' : ''
              }`}
            >
              <ReactMarkdown>{message.content || ' '}</ReactMarkdown>
            </div>
          </div>
        )}

        {!message.streaming && message.response && (
          <div className="flex flex-col gap-2">
            <p className="text-xs font-medium text-ink-400 uppercase tracking-wider">
              Sources · {message.response.sources.length} chunks
            </p>
            <div className="flex flex-wrap gap-2">
              {message.response.sources.map((s, i) => (
                <button
                  key={s.chunk_id}
                  onClick={() => onOpenSource(s)}
                  className="group flex items-center gap-2 text-xs font-mono px-2.5 py-1.5 rounded-lg border border-ink-700 bg-ink-850 hover:border-brand-500/50 hover:bg-ink-800 transition-colors"
                >
                  <span className="text-brand-400">#{i + 1}</span>
                  <span className="text-ink-200 group-hover:text-ink-100">
                    {s.file_path.split('/').slice(-2).join('/')}
                  </span>
                  <span className="text-ink-400">
                    :{s.start_line}
                  </span>
                </button>
              ))}
            </div>
            {message.response.reranked && (
              <p className="text-[11px] text-ink-400 font-mono">
                cross-encoder re-ranked · {message.response.retrieval_mode} retrieval ·{' '}
                {message.response.model}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

export function useAutoScroll(deps: unknown[]) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    ref.current?.scrollTo({ top: ref.current.scrollHeight })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return ref
}

export function RetrievalPending({ phase }: { phase: string }) {
  return (
    <div className="flex items-center gap-3 text-sm text-ink-300">
      <Search className="w-4 h-4 text-brand-400 animate-pulse" />
      <span>{phase}</span>
      <span className="flex gap-1">
        {[0, 1, 2].map((i) => (
          <span
            key={i}
            className="w-1.5 h-1.5 rounded-full bg-brand-400"
            style={{ animation: `pulse-dot 1.2s ease-in-out ${i * 0.2}s infinite` }}
          />
        ))}
      </span>
    </div>
  )
}

export function useStreamingChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [busy, setBusy] = useState(false)
  const [phase, setPhase] = useState('Retrieving code…')

  const reset = () => setMessages([])
  const updateLast = (patch: Partial<ChatMessage>) =>
    setMessages((prev) => {
      const next = [...prev]
      const last = next[next.length - 1]
      if (last && last.role === 'assistant') next[next.length - 1] = { ...last, ...patch }
      return next
    })

  return { messages, setMessages, busy, setBusy, phase, setPhase, reset, updateLast }
}
