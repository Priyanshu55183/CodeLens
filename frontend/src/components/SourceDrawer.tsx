import { X } from 'lucide-react'
import type { ChunkInfo } from '../types'
import { CodeBlock } from './CodeBlock'

interface SourceDrawerProps {
  source: ChunkInfo | null
  onClose: () => void
}

export function SourceDrawer({ source, onClose }: SourceDrawerProps) {
  if (!source) return null

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="absolute inset-0 bg-black/60 backdrop-blur-sm"
        onClick={onClose}
        aria-hidden
      />
      <aside
        className="relative w-full max-w-2xl h-full bg-ink-900 border-l border-ink-700 shadow-2xl flex flex-col animate-[fade-up_0.25s_ease-out]"
        role="dialog"
        aria-label="Source viewer"
      >
        <div className="flex items-start justify-between gap-4 px-6 py-4 border-b border-ink-700">
          <div className="min-w-0">
            <p className="font-mono text-sm text-brand-300 truncate">{source.file_path}</p>
            <p className="mt-1 text-xs text-ink-400">
              Lines {source.start_line}–{source.end_line}
              {source.symbol_name && (
                <>
                  {' · '}
                  <span className="text-ink-200">{source.symbol_name}</span>
                  {source.symbol_type && <span className="text-ink-400"> ({source.symbol_type})</span>}
                  {source.parent_class && <span className="text-ink-400"> in {source.parent_class}</span>}
                </>
              )}
            </p>
          </div>
          <button
            onClick={onClose}
            className="shrink-0 p-2 rounded-lg text-ink-400 hover:text-ink-100 hover:bg-ink-800 transition-colors"
            aria-label="Close source viewer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
        <div className="flex-1 overflow-auto p-6">
          <CodeBlock code={source.content} language={source.language} maxHeight="none" />
        </div>
        <div className="px-6 py-3 border-t border-ink-700 text-xs text-ink-400 font-mono">
          Citation: [{source.citation}]
        </div>
      </aside>
    </div>
  )
}
