import { useCallback, useEffect, useState } from 'react'
import type { AskOptions, AskResponse, ChunkInfo, IndexResponse } from '../types'
import {
  ApiRequestError,
  askRepoStream,
  findSymbol,
  getRepoStatus,
  indexRepo,
} from './api'
import {
  demoAskStream,
  demoFindResponse,
  demoIndexRepo,
  demoGetRepoStatus,
  isBackendUnavailableError,
} from './demo'

export type BackendMode = 'live' | 'demo'

let cachedMode: BackendMode | null = null

export function getCachedMode(): BackendMode {
  return cachedMode ?? 'demo'
}

/**
 * Runs a live API call and transparently falls back to the demo dataset when
 * the Python backend isn't reachable. `onMode` fires whenever the mode is
 * (re)detected so the header badge stays in sync.
 */
export async function withFallback<T>(
  live: () => Promise<T>,
  demo: () => Promise<T>,
  onMode?: (mode: BackendMode) => void,
): Promise<{ result: T; mode: BackendMode }> {
  try {
    const result = await live()
    cachedMode = 'live'
    onMode?.('live')
    return { result, mode: 'live' }
  } catch (err) {
    if (isBackendUnavailableError(err)) {
      cachedMode = 'demo'
      onMode?.('demo')
      return { result: await demo(), mode: 'demo' }
    }
    throw err
  }
}

export function useBackendStatus() {
  const [mode, setMode] = useState<BackendMode>(getCachedMode())

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const res = await fetch('/api/health', { signal: AbortSignal.timeout(2500) })
        if (!cancelled) {
          cachedMode = res.ok ? 'live' : 'demo'
          setMode(cachedMode)
        }
      } catch {
        if (!cancelled) {
          cachedMode = 'demo'
          setMode('demo')
        }
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  return mode
}

export interface WorkspaceCallbacks {
  onModeChange?: (mode: BackendMode) => void
}

export function useCodeLens() {
  const [indexing, setIndexing] = useState(false)
  const [indexResult, setIndexResult] = useState<IndexResponse | null>(null)

  const index = useCallback(
    async (repoUrl: string) => {
      setIndexing(true)
      try {
        const { result } = await withFallback(
          () => indexRepo(repoUrl),
          () => demoIndexRepo(repoUrl),
        )
        setIndexResult(result)
        return result
      } finally {
        setIndexing(false)
      }
    },
    [],
  )

  const ask = useCallback(
    async (
      repoUrl: string,
      question: string,
      options: AskOptions,
      onToken: (token: string) => void,
    ): Promise<AskResponse> => {
      const { result } = await withFallback(
        () => askRepoStream(repoUrl, question, options, onToken),
        () => demoAskStream(repoUrl, question, options, onToken),
      )
      return result
    },
    [],
  )

  const find = useCallback(
    async (repoUrl: string, symbol: string, symbolType: string | null, fuzzy: boolean) => {
      const { result } = await withFallback(
        () => findSymbol(repoUrl, symbol, { symbol_type: symbolType, fuzzy }),
        () => demoFindResponse(symbol),
      )
      return result
    },
    [],
  )

  const status = useCallback(
    async (repoUrl: string) => {
      const { result } = await withFallback(
        () => getRepoStatus(repoUrl),
        () => demoGetRepoStatus(repoUrl),
      )
      return result
    },
    [],
  )

  return { index, indexing, indexResult, ask, find, status }
}

export { ApiRequestError }
export type { ChunkInfo }
