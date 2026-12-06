import type {
  AskResponse,
  AskOptions,
  FindResponse,
  HealthResponse,
  IndexResponse,
  RepoStatusResponse,
} from '../types'

const BASE = '/api'

export class ApiRequestError extends Error {
  status: number
  code: string
  detail?: string | null

  constructor(status: number, code: string, message: string, detail?: string | null) {
    super(message)
    this.status = status
    this.code = code
    this.detail = detail
  }
}

async function unwrap<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let body: { error?: string; message?: string; detail?: string } = {}
    try {
      body = await res.json()
    } catch {
      // non-JSON error body
    }
    throw new ApiRequestError(
      res.status,
      body.error ?? `http_${res.status}`,
      body.message ?? res.statusText,
      body.detail ?? null,
    )
  }
  return res.json() as Promise<T>
}

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch(`${BASE}/health`)
  return unwrap<HealthResponse>(res)
}

export async function getRepoStatus(repoUrl: string): Promise<RepoStatusResponse> {
  const res = await fetch(`${BASE}/repos/status?repo_url=${encodeURIComponent(repoUrl)}`)
  return unwrap<RepoStatusResponse>(res)
}

export async function indexRepo(repoUrl: string): Promise<IndexResponse> {
  const res = await fetch(`${BASE}/repos/index`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ repo_url: repoUrl }),
  })
  return unwrap<IndexResponse>(res)
}

export async function askRepo(
  repoUrl: string,
  question: string,
  options: AskOptions = {},
): Promise<AskResponse> {
  const res = await fetch(`${BASE}/repos/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ repo_url: repoUrl, question, ...options }),
  })
  return unwrap<AskResponse>(res)
}

export async function findSymbol(
  repoUrl: string,
  symbol: string,
  options: { symbol_type?: string | null; fuzzy?: boolean; use_reranker?: boolean } = {},
): Promise<FindResponse> {
  const body: Record<string, unknown> = { repo_url: repoUrl, symbol, ...options }
  if (!body.symbol_type) delete body.symbol_type
  const res = await fetch(`${BASE}/repos/find`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  return unwrap<FindResponse>(res)
}

export async function askRepoStream(
  repoUrl: string,
  question: string,
  options: AskOptions,
  onToken: (token: string) => void,
): Promise<AskResponse> {
  const res = await fetch(`${BASE}/repos/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ repo_url: repoUrl, question, ...options }),
  })
  if (!res.ok) {
    await unwrap<unknown>(res).catch((e) => {
      throw e
    })
  }

  const reader = res.body?.getReader()
  if (!reader) throw new ApiRequestError(500, 'no_stream', 'Streaming not supported.')

  const decoder = new TextDecoder()
  let buffer = ''
  let done: AskResponse | null = null
  let sawError = false

  for (;;) {
    const { done: streamDone, value } = await reader.read()
    if (streamDone) break
    buffer += decoder.decode(value, { stream: true })
    let sep: number
    while ((sep = buffer.indexOf('\n\n')) !== -1) {
      const rawEvent = buffer.slice(0, sep)
      buffer = buffer.slice(sep + 2)
      let event = ''
      let data = ''
      for (const line of rawEvent.split('\n')) {
        if (line.startsWith('event: ')) event = line.slice(7)
        if (line.startsWith('data: ')) data = line.slice(6)
      }
      if (!data) continue
      const payload = JSON.parse(data)
      if (event === 'token') onToken(payload.token)
      if (event === 'done') {
        done = payload as AskResponse
      }
      if (event === 'error') {
        sawError = true
        throw new ApiRequestError(500, payload.error ?? 'stream_failed', payload.message ?? 'Stream failed.')
      }
    }
  }
  if (sawError || !done) {
    throw new ApiRequestError(500, 'stream_failed', 'The stream ended without a final answer.')
  }
  return done
}
