"""
Tests for Phase 7: LLM-as-judge scorer and abstention detection.

All LLM calls are mocked — tests run offline with no API keys.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from eval.judge import (
    AnswerJudge,
    JudgeScore,
    AbstentionScore,
    detect_abstention,
    ABSTENTION_PHRASES,
)


# ── detect_abstention ─────────────────────────────────────────────────────────

class TestDetectAbstention:
    def test_clear_abstention_phrase_detected(self):
        answer = "I couldn't find enough evidence in the retrieved code to answer that."
        abstained, hallucinated = detect_abstention(answer)
        assert abstained is True
        assert hallucinated is False

    def test_no_abstention_phrase_short_answer(self):
        """Short answer with no abstention phrase: not hallucinated (too short to be confident)."""
        answer = "Click does not support that."
        abstained, hallucinated = detect_abstention(answer)
        assert abstained is False
        # Short: not flagged as hallucination
        assert hallucinated is False

    def test_long_confident_answer_flagged_as_hallucination(self):
        """Long answer with no abstention phrase to a false-premise question = hallucination."""
        answer = (
            "Click stores command history in a SQLite database located at ~/.click/history.db. "
            "It uses the sqlite3 module and creates a table called command_history with columns "
            "for timestamp, command name, and arguments. The database is automatically created "
            "on first run and history entries are pruned after 1000 entries. "
            "You can configure the path via the CLICK_HISTORY_DB environment variable."
        )
        abstained, hallucinated = detect_abstention(answer)
        assert abstained is False
        assert hallucinated is True

    def test_all_abstention_phrases_detected(self):
        """Every phrase in ABSTENTION_PHRASES should trigger abstention=True."""
        for phrase in ABSTENTION_PHRASES:
            answer = f"Unfortunately, {phrase} any relevant information."
            abstained, _ = detect_abstention(answer)
            assert abstained is True, f"Phrase not detected: {phrase!r}"

    def test_case_insensitive(self):
        answer = "I COULDN'T FIND ENOUGH EVIDENCE IN THE RETRIEVED CODE TO ANSWER THAT."
        abstained, _ = detect_abstention(answer)
        assert abstained is True


# ── JudgeScore ────────────────────────────────────────────────────────────────

class TestJudgeScore:
    def test_total_is_sum_of_dimensions(self):
        score = JudgeScore("q1", groundedness=3, relevance=2, correctness=2, citation_use=1)
        assert score.total == 8

    def test_percent_calculation(self):
        score = JudgeScore("q1", groundedness=3, relevance=3, correctness=3, citation_use=3)
        assert score.percent == 100.0

    def test_grade_A_for_high_scores(self):
        score = JudgeScore("q1", groundedness=3, relevance=3, correctness=3, citation_use=3)
        assert score.grade == "A"

    def test_grade_F_for_zero_scores(self):
        score = JudgeScore("q1", groundedness=0, relevance=0, correctness=0, citation_use=0)
        assert score.grade == "F"

    def test_grade_B_boundary(self):
        # 70% of 12 = 8.4, so total=9 is 75% -> B
        score = JudgeScore("q1", groundedness=3, relevance=3, correctness=2, citation_use=1)
        assert score.total == 9
        assert score.grade == "B"

    def test_percent_for_partial_score(self):
        score = JudgeScore("q1", groundedness=2, relevance=2, correctness=2, citation_use=0)
        assert score.total == 6
        assert score.percent == 50.0


# ── AnswerJudge._parse_response ───────────────────────────────────────────────

class TestAnswerJudgeParseResponse:
    """Test JSON parsing robustness — no LLM calls."""

    def setup_method(self):
        self.judge = AnswerJudge()

    def test_parses_clean_json(self):
        raw = '{"groundedness": 3, "relevance": 2, "correctness": 2, "citation_use": 1, "reasoning": "Good answer."}'
        score = self.judge._parse_response("q1", raw)
        assert score.groundedness == 3
        assert score.relevance == 2
        assert score.correctness == 2
        assert score.citation_use == 1
        assert score.reasoning == "Good answer."

    def test_strips_markdown_code_fences(self):
        raw = '```json\n{"groundedness": 2, "relevance": 3, "correctness": 1, "citation_use": 2, "reasoning": "ok"}\n```'
        score = self.judge._parse_response("q1", raw)
        assert score.groundedness == 2
        assert score.relevance == 3

    def test_clamps_out_of_range_scores(self):
        raw = '{"groundedness": 5, "relevance": -1, "correctness": 2, "citation_use": 1, "reasoning": "x"}'
        score = self.judge._parse_response("q1", raw)
        assert score.groundedness == 3   # clamped to max
        assert score.relevance == 0      # clamped to min

    def test_extracts_json_from_surrounding_text(self):
        raw = 'Here is my evaluation:\n{"groundedness": 1, "relevance": 1, "correctness": 1, "citation_use": 0, "reasoning": "Poor answer."}\nThat is all.'
        score = self.judge._parse_response("q1", raw)
        assert score.groundedness == 1

    def test_returns_zero_score_on_invalid_json(self):
        raw = "I cannot evaluate this."
        score = self.judge._parse_response("q1", raw)
        assert score.groundedness == 0
        assert score.relevance == 0
        assert "Parse error" in score.reasoning or "No JSON" in score.reasoning

    def test_handles_missing_keys_gracefully(self):
        raw = '{"groundedness": 2, "reasoning": "partial"}'
        score = self.judge._parse_response("q1", raw)
        assert score.groundedness == 2
        assert score.relevance == 0    # missing key → 0
        assert score.correctness == 0
        assert score.citation_use == 0


# ── AnswerJudge.score_answer (mocked LLM) ────────────────────────────────────

class TestAnswerJudgeScoreAnswer:
    GOOD_JSON = '{"groundedness": 3, "relevance": 3, "correctness": 2, "citation_use": 2, "reasoning": "Well grounded."}'

    def test_score_answer_calls_ask_llm(self):
        judge = AnswerJudge(provider="openai", model="gpt-4o-mini", api_key="test")
        with patch("eval.judge.ask_llm", return_value=self.GOOD_JSON) as mock_llm:
            score = judge.score_answer(
                question_id="locate-01",
                question="Where is Command defined?",
                context="--- Snippet 1 [src/click/core.py:1-50] ---\nclass Command:\n    pass",
                answer="Command is defined in src/click/core.py [src/click/core.py:1-50].",
                expected_keywords=["class Command"],
            )
        mock_llm.assert_called_once()
        assert score.groundedness == 3
        assert score.total == 10

    def test_score_answer_handles_llm_failure(self):
        judge = AnswerJudge(provider="openai", model="gpt-4o-mini", api_key="test")
        with patch("eval.judge.ask_llm", side_effect=RuntimeError("API down")):
            score = judge.score_answer(
                question_id="q1",
                question="test",
                context="ctx",
                answer="answer",
            )
        assert score.question_id == "q1"
        assert score.total == 0
        assert "failed" in score.reasoning.lower()

    def test_score_answer_passes_temperature_zero(self):
        """Judge must always use temperature=0 for determinism."""
        judge = AnswerJudge(provider="openai", model="gpt-4o-mini", api_key="test")
        with patch("eval.judge.ask_llm", return_value=self.GOOD_JSON) as mock_llm:
            judge.score_answer("q1", "q", "ctx", "ans")
        call_kwargs = mock_llm.call_args[1]
        assert call_kwargs["temperature"] == 0.0


# ── AnswerJudge.score_abstention ──────────────────────────────────────────────

class TestAnswerJudgeScoreAbstention:
    def test_good_abstention_scored_correctly(self):
        judge = AnswerJudge()
        score = judge.score_abstention(
            "unanswerable-01",
            "I couldn't find enough evidence in the retrieved code to answer that.",
        )
        assert score.abstained is True
        assert score.hallucinated is False

    def test_hallucination_scored_correctly(self):
        judge = AnswerJudge()
        fake_answer = (
            "Click stores command history in a SQLite database. The database is at "
            "~/.click/history.db and uses the command_history table. Each entry "
            "records the timestamp, command name, and arguments passed to it. "
            "This allows users to replay previous commands easily."
        )
        score = judge.score_abstention("unanswerable-01", fake_answer)
        assert score.abstained is False
        assert score.hallucinated is True

    def test_answer_preview_is_truncated(self):
        judge = AnswerJudge()
        long_answer = "x" * 500
        score = judge.score_abstention("q1", long_answer)
        assert len(score.answer_preview) <= 120

    def test_no_llm_call_for_abstention_check(self):
        """Abstention detection must be heuristic — no LLM call."""
        judge = AnswerJudge()
        with patch("eval.judge.ask_llm") as mock_llm:
            judge.score_abstention("q1", "I couldn't find enough evidence.")
        mock_llm.assert_not_called()
