"""
LLM-as-Judge answer quality scorer (Phase 7).

Design decisions:
- We use a structured rubric with four dimensions, each scored 0-3.
  Rubric-based scoring is more reliable than open-ended "rate this 1-10"
  because the judge has explicit criteria to follow — less variance.
- The judge receives the QUESTION, the ANSWER, and the CODE CONTEXT
  (retrieved chunks) in one prompt. It can only verify groundedness if it
  sees the same context the answerer used.
- We ask the judge to output JSON. JSON-mode / structured output prevents
  free-text drift and makes scores easy to parse and aggregate.
- Separate judge call from main LLM: the judge always uses settings.llm_provider
  unless overridden — same provider, fresh context, zero contamination.
- Abstention detection: regex + keyword heuristics BEFORE calling the LLM judge.
  This is fast and free. We only call the judge for non-trivial cases.
- All scores are integers 0-3. This avoids half-point debates and maps cleanly
  to: poor / partial / good / excellent.

Scoring dimensions:
  groundedness  — is every claim in the answer backed by the retrieved code?
  relevance     — does the answer actually address the question?
  correctness   — does the answer mention the expected keywords/files?
  citation_use  — does the answer cite sources in [file:line] format?

Abstention scoring (unanswerable questions):
  abstained     — True/False: did the model correctly refuse to answer?
  hallucinated  — True/False: did the model invent a false answer?
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from codelens.app.llm_client import ask_llm

logger = logging.getLogger(__name__)


# ── Score constants ───────────────────────────────────────────────────────────

SCORE_MIN = 0
SCORE_MAX = 3

# Phrases that strongly indicate a correct abstention
ABSTENTION_PHRASES = [
    "couldn't find",
    "could not find",
    "i couldn't find",
    "i could not find",
    "not enough evidence",
    "no evidence",
    "insufficient evidence",
    "the retrieved code does not",
    "the snippets do not",
    "no relevant code",
    "not found in the",
    "does not appear",
    "i cannot find",
    "i can't find",
    "there is no",
    "there's no",
    "no information",
]


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class JudgeScore:
    """LLM-as-judge scores for a single answerable question."""

    question_id: str
    groundedness: int = 0    # 0-3: claims backed by retrieved code
    relevance: int = 0       # 0-3: answer addresses the question
    correctness: int = 0     # 0-3: expected keywords/files mentioned
    citation_use: int = 0    # 0-3: uses [file:line] citations
    reasoning: str = ""      # Judge's brief explanation
    raw_response: str = ""   # Full judge output (for debugging)

    @property
    def total(self) -> int:
        """Sum of all dimension scores (max = 12)."""
        return self.groundedness + self.relevance + self.correctness + self.citation_use

    @property
    def percent(self) -> float:
        """Score as a percentage of the maximum (12)."""
        return round(self.total / 12 * 100, 1)

    @property
    def grade(self) -> str:
        """Human-readable grade based on percentage."""
        if self.percent >= 85:
            return "A"
        elif self.percent >= 70:
            return "B"
        elif self.percent >= 50:
            return "C"
        elif self.percent >= 30:
            return "D"
        return "F"


@dataclass
class AbstentionScore:
    """Abstention result for an unanswerable question."""

    question_id: str
    abstained: bool = False       # True if model correctly refused to answer
    hallucinated: bool = False    # True if model invented a false answer
    answer_preview: str = ""      # First 120 chars of the answer


# ── Judge prompt ──────────────────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """\
You are an expert code-QA evaluator. Your task is to score an AI assistant's
answer to a question about a software codebase.

You will receive:
1. The QUESTION asked
2. The CODE CONTEXT (code snippets that were retrieved and given to the assistant)
3. The ANSWER produced by the assistant
4. EXPECTED KEYWORDS that a good answer should mention (optional hints)

Score the answer on FOUR dimensions, each from 0 to 3:

GROUNDEDNESS (0-3): Are all claims in the answer supported by the provided code snippets?
  3 = Every claim is directly backed by the code context with citations
  2 = Most claims are backed; minor unsupported details
  1 = Some claims are backed but key claims are unverified or vague
  0 = Claims are mostly unsupported or contradict the code

RELEVANCE (0-3): Does the answer directly address what was asked?
  3 = Fully answers the question, nothing irrelevant
  2 = Mostly on-topic with minor tangents
  1 = Partially addresses the question
  0 = Off-topic or completely misses the question

CORRECTNESS (0-3): Does the answer include the key facts (files, class/function names, concepts)?
  3 = All expected facts are present and accurate
  2 = Most key facts are correct; minor gaps
  1 = Some correct facts but important ones are missing or wrong
  0 = Wrong or missing key facts

CITATION_USE (0-3): Does the answer cite sources using [file_path:lines] format?
  3 = Every factual claim has a citation
  2 = Most claims are cited
  1 = A few citations present
  0 = No citations at all

Respond ONLY with valid JSON in this exact format (no markdown, no extra text):
{
  "groundedness": <0-3>,
  "relevance": <0-3>,
  "correctness": <0-3>,
  "citation_use": <0-3>,
  "reasoning": "<one sentence explaining the scores>"
}
"""


def _build_judge_prompt(
    question: str,
    context: str,
    answer: str,
    expected_keywords: list[str],
) -> str:
    """Build the judge's evaluation prompt."""
    kw_hint = ", ".join(expected_keywords) if expected_keywords else "(none provided)"
    return (
        f"## Question\n{question}\n\n"
        f"## Code Context (what the assistant was given)\n{context}\n\n"
        f"## Assistant's Answer\n{answer}\n\n"
        f"## Expected Keywords (hints for correctness scoring)\n{kw_hint}\n\n"
        f"## Your Evaluation\nScore the answer on the four dimensions and respond with JSON only."
    )


# ── Abstention detection ──────────────────────────────────────────────────────

def detect_abstention(answer: str) -> tuple[bool, bool]:
    """Detect if the answer correctly abstains or halluccinates.

    Args:
        answer: The LLM's answer text.

    Returns:
        (abstained, hallucinated):
          abstained    — True if a clear abstention phrase is found.
          hallucinated — True if the answer is long and has no abstention phrase
                         (heuristic: long confident answer to a false-premise Q).
    """
    answer_lower = answer.lower()
    abstained = any(phrase in answer_lower for phrase in ABSTENTION_PHRASES)
    # Heuristic: 200+ char answer with no abstention phrase → likely hallucinated
    hallucinated = not abstained and len(answer.strip()) > 200
    return abstained, hallucinated


# ── Main scorer ───────────────────────────────────────────────────────────────

class AnswerJudge:
    """LLM-as-judge for CodeLens answer quality.

    Usage:
        judge = AnswerJudge(provider="openai", model="gpt-4o-mini", api_key="sk-...")
        score = judge.score_answer(
            question_id="locate-01",
            question="Where is the Command class?",
            context=context_str,
            answer=answer_str,
            expected_keywords=["class Command"],
        )
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        api_key: str = "",
    ):
        """Initialize the judge.

        Args:
            provider: LLM provider to use for judging.
            model: Model name.
            api_key: API key.
        """
        self.provider = provider
        self.model = model
        self.api_key = api_key

    def score_answer(
        self,
        question_id: str,
        question: str,
        context: str,
        answer: str,
        expected_keywords: list[str] | None = None,
    ) -> JudgeScore:
        """Score an answer using the LLM judge.

        Args:
            question_id: ID for tracking (e.g., "locate-01").
            question: The original question text.
            context: The code context that was given to the answerer.
            answer: The answer to evaluate.
            expected_keywords: Hint words a correct answer should mention.

        Returns:
            JudgeScore with dimension scores and reasoning.
        """
        prompt = _build_judge_prompt(
            question=question,
            context=context,
            answer=answer,
            expected_keywords=expected_keywords or [],
        )

        logger.info("Judge scoring question_id=%s", question_id)

        try:
            raw = ask_llm(
                prompt=prompt,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                provider=self.provider,
                model=self.model,
                api_key=self.api_key,
                temperature=0.0,
                max_tokens=512,
            )
        except Exception as exc:
            logger.error("Judge LLM call failed for %s: %s", question_id, exc)
            return JudgeScore(
                question_id=question_id,
                reasoning=f"Judge call failed: {exc}",
            )

        return self._parse_response(question_id, raw)

    def score_abstention(
        self,
        question_id: str,
        answer: str,
    ) -> AbstentionScore:
        """Check if the model correctly abstained on an unanswerable question.

        Uses heuristic phrase detection — no LLM call needed.

        Args:
            question_id: ID for tracking.
            answer: The model's answer.

        Returns:
            AbstentionScore indicating abstained/hallucinated.
        """
        abstained, hallucinated = detect_abstention(answer)
        score = AbstentionScore(
            question_id=question_id,
            abstained=abstained,
            hallucinated=hallucinated,
            answer_preview=answer[:120].replace("\n", " "),
        )
        logger.info(
            "Abstention check %s: abstained=%s hallucinated=%s",
            question_id, abstained, hallucinated,
        )
        return score

    def _parse_response(self, question_id: str, raw: str) -> JudgeScore:
        """Parse the JSON response from the judge LLM.

        Falls back gracefully if the model returns malformed JSON.
        """
        # Strip markdown code fences if model added them
        cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
        cleaned = cleaned.rstrip("`").strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to extract a JSON object with regex
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    logger.warning("Judge returned unparseable JSON for %s: %s", question_id, raw[:200])
                    return JudgeScore(question_id=question_id, reasoning="Parse error", raw_response=raw)
            else:
                logger.warning("Judge returned no JSON for %s: %s", question_id, raw[:200])
                return JudgeScore(question_id=question_id, reasoning="No JSON found", raw_response=raw)

        def _clamp(val, key: str) -> int:
            try:
                return max(SCORE_MIN, min(SCORE_MAX, int(data.get(key, 0))))
            except (TypeError, ValueError):
                return 0

        return JudgeScore(
            question_id=question_id,
            groundedness=_clamp(data, "groundedness"),
            relevance=_clamp(data, "relevance"),
            correctness=_clamp(data, "correctness"),
            citation_use=_clamp(data, "citation_use"),
            reasoning=str(data.get("reasoning", ""))[:300],
            raw_response=raw,
        )
