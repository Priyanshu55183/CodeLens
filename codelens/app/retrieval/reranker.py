"""
Cross-encoder re-ranker for CodeLens (Phase 8).

Design decisions:
- We use a cross-encoder rather than a bi-encoder for re-ranking.
  A bi-encoder (like the vector store) encodes query and document independently.
  A cross-encoder sees (query, document) concatenated in a single forward pass —
  much slower but significantly more accurate for relevance scoring.
- We use sentence-transformers because it provides a clean CrossEncoder API that
  works with any compatible HuggingFace model and runs locally (no API cost).
- Default model: 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    - MiniLM-L-6: 22M params, runs fast on CPU (~50ms per 10 chunks)
    - Trained on MS MARCO passage ranking (question-passage relevance)
    - Score range: raw logits (~-10 to +10). Higher = more relevant.
    - Alternatives in the docstring below if users want better quality.
- Lazy loading: the model is loaded on first use, not at import time.
  This keeps server startup fast and avoids downloading weights unless reranking
  is actually enabled.
- The re-ranker is purely a post-processing step — it takes the top-K chunks
  from hybrid retrieval, rescores them, and returns top-N (N ≤ K).
  It never fetches new chunks from the index.
- Graceful fallback: if sentence_transformers is not installed, we log a warning
  and return chunks unmodified (sorted by original score). This means the rest
  of the system keeps working even without the optional dependency.

Alternative models (sorted by quality vs speed tradeoff):
  Faster / smaller:
    - cross-encoder/ms-marco-TinyBERT-L-2-v2  (4M params, ~5ms/10 chunks)
    - cross-encoder/ms-marco-MiniLM-L-2-v2   (11M params, ~25ms/10 chunks)
  Better quality:
    - cross-encoder/ms-marco-MiniLM-L-12-v2  (33M params, ~100ms/10 chunks)
    - cross-encoder/ms-marco-electra-base     (110M params, ELECTRA, GPU recommended)
    - BAAI/bge-reranker-base                  (278M params, multilingual)

Usage:
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(query="how does auth work?", chunks=retrieved_chunks, top_n=5)
"""

from __future__ import annotations

import logging
from dataclasses import replace

from codelens.app.retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Re-ranks retrieved code chunks using a cross-encoder model.

    The cross-encoder scores each (query, chunk_content) pair jointly —
    this is more accurate than the independent bi-encoder embeddings used in
    the vector store, at the cost of being slower.

    Usage:
        reranker = CrossEncoderReranker(model="cross-encoder/ms-marco-MiniLM-L-6-v2")
        reranked = reranker.rerank(
            query="Where is the Command class defined?",
            chunks=hybrid_results,  # up to 2*top_k chunks
            top_n=10,               # final number to return
        )
    """

    def __init__(self, model: str = DEFAULT_RERANKER_MODEL):
        """Initialise the re-ranker (model weights are loaded lazily).

        Args:
            model: HuggingFace model identifier for the cross-encoder.
        """
        self.model_name = model
        self._model = None  # Lazy load on first rerank() call

    def _load_model(self):
        """Load the cross-encoder model. Called on first use."""
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            logger.info("Loaded re-ranker model: %s", self.model_name)
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for re-ranking. "
                "Install it with: pip install sentence-transformers"
            ) from exc

    @property
    def model(self):
        """Lazy-load the cross-encoder model on first access."""
        if self._model is None:
            self._load_model()
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """Re-rank chunks by cross-encoder relevance to the query.

        Algorithm:
            1. Build (query, chunk_content) pairs.
            2. Score all pairs in one batch forward pass.
            3. Sort by score descending (higher = more relevant).
            4. Store the cross-encoder score in RetrievedChunk.distance
               (positive values are more relevant).
            5. Return top_n chunks.

        Args:
            query: The user question or search string.
            chunks: Candidate chunks from hybrid retrieval (pre-filtered).
            top_n: Maximum chunks to return. None means return all, re-sorted.

        Returns:
            Chunks re-sorted by cross-encoder score, limited to top_n.
        """
        if not chunks:
            return []

        if top_n is None:
            top_n = len(chunks)

        # Build input pairs: (query, document_content)
        # We prepend [FILE: ...] to give the model file path context
        pairs = [
            (query, f"[FILE: {c.file_path}]\n{c.content}")
            for c in chunks
        ]

        logger.info(
            "Re-ranking %d chunks with model %s (returning top %d)",
            len(chunks),
            self.model_name,
            top_n,
        )

        try:
            scores = self.model.predict(pairs)
        except Exception as exc:
            logger.error("Cross-encoder scoring failed: %s. Returning unmodified chunks.", exc)
            return chunks[:top_n]

        # Pair each chunk with its score
        scored = sorted(
            zip(chunks, scores),
            key=lambda t: float(t[1]),
            reverse=True,
        )

        reranked: list[RetrievedChunk] = []
        for chunk, score in scored[:top_n]:
            # Store the cross-encoder score as `distance` for downstream inspection.
            # Positive = more relevant (unlike cosine distance where lower = better).
            reranked.append(replace(chunk, distance=round(float(score), 6)))

        logger.debug(
            "Re-ranking complete. Top score: %.4f, bottom score: %.4f",
            float(scored[0][1]) if scored else 0.0,
            float(scored[min(top_n, len(scored)) - 1][1]) if scored else 0.0,
        )

        return reranked

    @staticmethod
    def is_available() -> bool:
        """Check if sentence-transformers is installed without loading the model."""
        try:
            import sentence_transformers  # noqa: F401
            return True
        except ImportError:
            return False
