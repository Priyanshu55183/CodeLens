export interface ChunkInfo {
  chunk_id: string
  file_path: string
  start_line: number
  end_line: number
  language: string
  content: string
  score: number
  symbol_name: string
  symbol_type: string
  parent_class: string
  citation: string
}

export interface IndexResponse {
  owner: string
  repo: string
  commit_sha: string
  files_indexed: number
  chunks_created: number
  duration_seconds: number
  message: string
}

export interface AskResponse {
  question: string
  answer: string
  retrieval_mode: string
  chunks_retrieved: number
  sources: ChunkInfo[]
  provider: string
  model: string
  reranked: boolean
  reranker_model: string | null
}

export interface FindResponse {
  symbol: string
  symbol_type: string | null
  fuzzy: boolean
  total_found: number
  results: ChunkInfo[]
  reranked: boolean
  reranker_model: string | null
}

export interface RepoStatusResponse {
  owner: string
  repo: string
  indexed: boolean
  chunk_count: number
}

export interface HealthResponse {
  status: string
  version: string
  provider: string
  model: string
  retrieval_mode: string
}

export interface ApiError {
  error: string
  message: string
  detail?: string | null
}

export interface AskOptions {
  retrieval_mode?: 'hybrid' | 'vector' | 'bm25'
  top_k?: number
  use_reranker?: boolean
}
