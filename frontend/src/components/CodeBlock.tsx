import { useEffect, useRef, useState } from 'react'
import { Check, Copy } from 'lucide-react'

interface CodeBlockProps {
  code: string
  language?: string
  maxHeight?: string
}

/** Lightweight tokenizer-based highlighter for Python-ish snippets. */
export function highlightPython(code: string): string {
  let html = code
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/(&quot;[\s\S]*?&quot;|"[^"\n]*"|'[^'\n]*')/g, '<span class="text-accent-400">$1</span>')
    .replace(/(#[^\n<]*)/g, '<span class="text-ink-400 italic">$1</span>')
    .replace(
      /\b(def|class|return|if|else|elif|for|while|import|from|as|with|try|except|raise|in|not|and|or|is|None|True|False|yield|lambda|pass|break|continue|async|await|self)\b/g,
      '<span class="text-brand-400 font-medium">$1</span>',
    )
    .replace(
      /\b(\d+)\b/g,
      '<span class="text-warn-400">$1</span>',
    )
  html = html.replace(
    /def\s+(<span[^>]*>)?(\w+)(<\/span>)?\(/g,
    'def <span class="text-ink-100 font-semibold">$2</span>(',
  )
  return html
}

export function CodeBlock({ code, language = 'python', maxHeight = '20rem' }: CodeBlockProps) {
  const [copied, setCopied] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    return () => {
      if (timer.current) clearTimeout(timer.current)
    }
  }, [])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      timer.current = setTimeout(() => setCopied(false), 1500)
    } catch {
      // clipboard unavailable
    }
  }

  return (
    <div className="group/code relative rounded-lg border border-ink-700 bg-ink-900 overflow-hidden">
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-ink-700/60 bg-ink-850">
        <span className="text-[11px] font-mono text-ink-400 uppercase tracking-wider">{language}</span>
        <button
          onClick={copy}
          className="flex items-center gap-1 text-[11px] text-ink-400 hover:text-ink-100 transition-colors"
          aria-label="Copy code"
        >
          {copied ? <Check className="w-3.5 h-3.5 text-accent-400" /> : <Copy className="w-3.5 h-3.5" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre
        className="p-4 text-[13px] leading-relaxed font-mono overflow-auto"
        style={{ maxHeight }}
      >
        <code
          className="text-ink-200"
          dangerouslySetInnerHTML={{ __html: highlightPython(code) }}
        />
      </pre>
    </div>
  )
}
