"""
Tests for Phase 8: CrossEncoderReranker.

All cross-encoder model calls are mocked — tests run offline with
no model download and no GPU required.

Test coverage:
- rerank() returns chunks sorted by score descending
- top_n limiting works correctly
- score is stored in RetrievedChunk.distance
- empty chunk list returns empty list
- top_n=None returns all chunks re-sorted
- [FILE: ...] prefix is added to document content for the model
- model.predict() failure falls back gracefully to original order
- is_available() returns True/False based on import availability
- Lazy model loading: CrossEncoder not imported until rerank() is called
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, PropertyMock
import pytest

from codelens.app.retrieval.reranker import CrossEncoderReranker, DEFAULT_RERANKER_MODEL
from codelens.app.retrieval.vector_store import RetrievedChunk


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _make_chunk(n: int, distance: float = 0.5) -> RetrievedChunk:
    """Create a dummy RetrievedChunk for testing."""
    return RetrievedChunk(
        chunk_id=f"chunk-{n}",
        content=f"def function_{n}(): pass",
        file_path=f"src/module_{n}.py",
        start_line=10 * n,
        end_line=10 * n + 5,
        language="python",
        distance=distance,
        symbol_name=f"function_{n}",
        symbol_type="function",
        parent_class="",
        imports="",
    )


# ── CrossEncoderReranker.rerank ───────────────────────────────────────────────

class TestCrossEncoderRerankerRerank:
    """Tests for the core rerank() method with mocked CrossEncoder."""

    def _make_reranker_with_mock(self, scores: list[float]) -> tuple[CrossEncoderReranker, MagicMock]:
        """Create a CrossEncoderReranker with a mocked internal model."""
        reranker = CrossEncoderReranker(model="test-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = scores
        reranker._model = mock_model  # Bypass lazy loading
        return reranker, mock_model

    def test_rerank_sorts_by_score_descending(self):
        """Chunks should be returned highest-score-first."""
        chunks = [_make_chunk(1), _make_chunk(2), _make_chunk(3)]
        # chunk-2 gets highest score, chunk-3 middle, chunk-1 lowest
        reranker, _ = self._make_reranker_with_mock(scores=[0.1, 0.9, 0.5])

        result = reranker.rerank("query", chunks)

        assert result[0].chunk_id == "chunk-2"
        assert result[1].chunk_id == "chunk-3"
        assert result[2].chunk_id == "chunk-1"

    def test_rerank_stores_score_in_distance(self):
        """Cross-encoder score should be stored in RetrievedChunk.distance."""
        chunks = [_make_chunk(1), _make_chunk(2)]
        reranker, _ = self._make_reranker_with_mock(scores=[3.14, 1.59])

        result = reranker.rerank("query", chunks)

        # Sorted: chunk-1 (3.14) first, chunk-2 (1.59) second
        assert result[0].distance == pytest.approx(3.14, abs=1e-4)
        assert result[1].distance == pytest.approx(1.59, abs=1e-4)

    def test_rerank_respects_top_n(self):
        """Only top_n chunks should be returned."""
        chunks = [_make_chunk(i) for i in range(5)]
        scores = [0.9, 0.7, 0.5, 0.3, 0.1]
        reranker, _ = self._make_reranker_with_mock(scores=scores)

        result = reranker.rerank("query", chunks, top_n=3)

        assert len(result) == 3

    def test_rerank_top_n_none_returns_all(self):
        """top_n=None should return all chunks re-sorted."""
        chunks = [_make_chunk(i) for i in range(4)]
        scores = [0.4, 0.8, 0.2, 0.6]
        reranker, _ = self._make_reranker_with_mock(scores=scores)

        result = reranker.rerank("query", chunks, top_n=None)

        assert len(result) == 4

    def test_rerank_empty_chunks_returns_empty(self):
        """Empty input should return empty output without calling model."""
        reranker = CrossEncoderReranker()
        mock_model = MagicMock()
        reranker._model = mock_model

        result = reranker.rerank("query", [])

        assert result == []
        mock_model.predict.assert_not_called()

    def test_rerank_builds_pairs_with_file_prefix(self):
        """Each pair sent to model.predict should include [FILE: ...] prefix."""
        chunk = _make_chunk(1)
        reranker, mock_model = self._make_reranker_with_mock(scores=[1.0])
        mock_model.predict.return_value = [1.0]

        reranker.rerank("how does auth work?", [chunk])

        pairs = mock_model.predict.call_args[0][0]
        assert len(pairs) == 1
        query, doc = pairs[0]
        assert query == "how does auth work?"
        assert "[FILE: src/module_1.py]" in doc
        assert "def function_1(): pass" in doc

    def test_rerank_fallback_on_model_failure(self):
        """If model.predict() raises, original chunk order (trimmed) is returned."""
        chunks = [_make_chunk(1), _make_chunk(2), _make_chunk(3)]
        reranker = CrossEncoderReranker()
        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("CUDA out of memory")
        reranker._model = mock_model

        result = reranker.rerank("query", chunks, top_n=2)

        # Should fall back to original order, trimmed to top_n
        assert len(result) == 2
        assert result[0].chunk_id == "chunk-1"
        assert result[1].chunk_id == "chunk-2"

    def test_rerank_does_not_mutate_original_chunks(self):
        """rerank() should not modify the original chunk list or its objects."""
        chunk = _make_chunk(1, distance=0.42)
        original_distance = chunk.distance
        reranker, _ = self._make_reranker_with_mock(scores=[9.99])

        result = reranker.rerank("query", [chunk])

        # Original chunk is unchanged
        assert chunk.distance == original_distance
        # Returned chunk has new score
        assert result[0].distance == pytest.approx(9.99, abs=1e-4)

    def test_rerank_single_chunk(self):
        """Single chunk should be returned as-is (with updated score)."""
        chunk = _make_chunk(1)
        reranker, _ = self._make_reranker_with_mock(scores=[7.5])

        result = reranker.rerank("query", [chunk])

        assert len(result) == 1
        assert result[0].chunk_id == "chunk-1"
        assert result[0].distance == pytest.approx(7.5, abs=1e-4)

    def test_rerank_top_n_larger_than_chunks_returns_all(self):
        """Asking for more chunks than available should return all chunks."""
        chunks = [_make_chunk(1), _make_chunk(2)]
        reranker, _ = self._make_reranker_with_mock(scores=[0.8, 0.3])

        result = reranker.rerank("query", chunks, top_n=100)

        assert len(result) == 2

    def test_rerank_negative_scores_handled(self):
        """Cross-encoders can return negative logits — sorting should still work."""
        chunks = [_make_chunk(1), _make_chunk(2), _make_chunk(3)]
        # Scores: -5.0, -2.0, -8.0 → sorted: chunk-2, chunk-1, chunk-3
        reranker, _ = self._make_reranker_with_mock(scores=[-5.0, -2.0, -8.0])

        result = reranker.rerank("query", chunks)

        assert result[0].chunk_id == "chunk-2"  # -2.0 is highest
        assert result[1].chunk_id == "chunk-1"  # -5.0
        assert result[2].chunk_id == "chunk-3"  # -8.0 is lowest


# ── CrossEncoderReranker lazy loading ─────────────────────────────────────────

class TestCrossEncoderRerankerLazyLoad:
    """Tests for lazy model loading behaviour."""

    def test_model_not_loaded_at_init(self):
        """CrossEncoder should NOT be loaded when the object is created."""
        with patch("codelens.app.retrieval.reranker.CrossEncoderReranker._load_model") as mock_load:
            reranker = CrossEncoderReranker()
            mock_load.assert_not_called()

    def test_model_loaded_on_first_rerank(self):
        """_load_model() should be called on first access to .model property."""
        reranker = CrossEncoderReranker(model="test-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [1.0]

        with patch("codelens.app.retrieval.reranker.CrossEncoderReranker._load_model") as mock_load:
            # Simulate _load_model setting _model
            def side_effect():
                reranker._model = mock_model
            mock_load.side_effect = side_effect

            reranker.rerank("query", [_make_chunk(1)])
            mock_load.assert_called_once()

    def test_load_model_raises_import_error_when_not_installed(self):
        """_load_model() should raise ImportError with a helpful message."""
        reranker = CrossEncoderReranker()
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            with pytest.raises(ImportError, match="sentence-transformers"):
                reranker._load_model()

    def test_default_model_name(self):
        """Default model should be ms-marco-MiniLM-L-6-v2."""
        reranker = CrossEncoderReranker()
        assert reranker.model_name == DEFAULT_RERANKER_MODEL

    def test_custom_model_name(self):
        """Custom model name should be stored correctly."""
        reranker = CrossEncoderReranker(model="BAAI/bge-reranker-base")
        assert reranker.model_name == "BAAI/bge-reranker-base"


# ── CrossEncoderReranker.is_available ─────────────────────────────────────────

class TestIsAvailable:
    """Tests for the is_available() static method."""

    def test_is_available_true_when_installed(self):
        """is_available() should return True if sentence_transformers is importable."""
        mock_module = MagicMock()
        with patch.dict("sys.modules", {"sentence_transformers": mock_module}):
            assert CrossEncoderReranker.is_available() is True

    def test_is_available_false_when_not_installed(self):
        """is_available() should return False if sentence_transformers is missing."""
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            assert CrossEncoderReranker.is_available() is False
