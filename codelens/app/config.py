"""
Configuration module for CodeLens.

Design decision: All settings come from environment variables (via .env file).
This keeps secrets out of code and makes the app configurable without code changes.
We use pydantic's BaseSettings for automatic env var parsing and validation.
"""

from pathlib import Path
from pydantic_settings import BaseSettings
from codelens.app.llm_client import PROVIDER_DEFAULTS


class Settings(BaseSettings):
    """Application settings loaded from environment variables.
    
    Interview note: pydantic-settings automatically reads from .env files
    and validates types. If a required field is missing, you get a clear
    error at startup rather than a crash later.
    """

    # ── LLM Provider ──────────────────────────────────────────
    llm_provider: str = "openai"          # "openai" | "anthropic" | "gemini"
    llm_model: str = "gpt-4o-mini"        # Model for answering questions
    embedding_model: str = "text-embedding-3-small"  # Model for embeddings

    # ── API Keys ──────────────────────────────────────────────
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    # ── Optional ──────────────────────────────────────────────
    github_token: str = ""                 # For private repos

    # ── Storage ───────────────────────────────────────────────
    data_dir: Path = Path("./data")        # Root for all persistent data

    # ── Chunker ───────────────────────────────────────────────
    chunk_size_lines: int = 80             # Lines per chunk
    chunk_overlap_lines: int = 10          # Overlap between chunks
    use_treesitter: bool = True            # Use tree-sitter syntax-aware chunking (Phase 2)

    # ── Retrieval ─────────────────────────────────────────────
    top_k: int = 10                        # Number of chunks to retrieve
    retrieval_mode: str = "hybrid"         # "hybrid" | "vector" | "bm25" (Phase 3)
    rrf_k: int = 60                        # RRF smoothing constant
    dense_weight: float = 1.0              # Relative weight for dense vector search
    bm25_weight: float = 1.0               # Relative weight for sparse BM25 search

    # ── Re-Ranking (Phase 8) ───────────────────────────────────
    use_reranker: bool = False             # Enable cross-encoder re-ranking
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_k: int = 5               # Final chunks to return after re-ranking
    reranker_candidates: int = 20         # Candidates fetched for re-ranker to score

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    @property
    def repos_dir(self) -> Path:
        """Directory where cloned repos are stored."""
        return self.data_dir / "repos"

    @property
    def chroma_dir(self) -> Path:
        """Directory where ChromaDB persists data."""
        return self.data_dir / "chroma"

    @property
    def bm25_dir(self) -> Path:
        """Directory where BM25 index files are stored."""
        return self.data_dir / "bm25"

    @property
    def active_api_key(self) -> str:
        """Return the API key for the currently configured LLM provider.

        This means the CLI never needs a switch statement — it always calls
        settings.active_api_key regardless of which provider is set.
        """
        mapping = {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "gemini": self.gemini_api_key,
        }
        return mapping.get(self.llm_provider, "")

    @property
    def resolved_llm_model(self) -> str:
        """Return the configured model, falling back to the provider's default."""
        if self.llm_model:
            return self.llm_model
        return PROVIDER_DEFAULTS.get(self.llm_provider, "")


def get_settings() -> Settings:
    """Create and return a Settings instance.
    
    Not cached as a singleton so tests can override env vars freely.
    """
    return Settings()
