"""
Phase 7: Full end-to-end quality evaluation for CodeLens.

Extends the Phase 1 retrieval eval (Hit@K, MRR) with:
  - LLM answer generation for every question
  - LLM-as-judge scoring (groundedness, relevance, correctness, citation_use)
  - Abstention rate for unanswerable questions
  - Hallucination rate for unanswerable questions
  - Per-category breakdown (locate / explain / trace-flow / unanswerable)

Usage:
    python -m eval.run_quality_eval \\
        --repo-url https://github.com/pallets/click \\
        [--mode hybrid|vector|bm25] \\
        [--skip-judge]   # just generate answers, no LLM judging (faster/cheaper)

Output:
    - Rich tables printed to stdout
    - eval/results/quality_<mode>.json with full per-question results
"""

from __future__ import annotations

import json
import logging
import argparse
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track

from codelens.app.config import get_settings
from codelens.app.ingestion.cloner import parse_github_url
from codelens.app.retrieval import VectorStore, BM25Index, HybridRetriever, RetrievedChunk
from codelens.app.llm_client import ask_llm
from codelens.cli import SYSTEM_PROMPT, build_context, build_prompt
from eval.judge import AnswerJudge, JudgeScore, AbstentionScore

console = Console()
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
QUESTIONS_FILE = EVAL_DIR / "questions.json"


# ── Result data class ─────────────────────────────────────────────────────────

@dataclass
class QuestionResult:
    """Full result for one eval question (retrieval + answer + judge scores)."""

    # Identity
    question_id: str
    category: str
    question: str
    expected_files: list[str]
    expected_keywords: list[str]
    abstain_expected: bool

    # Retrieval metrics
    retrieved_files: list[str] = field(default_factory=list)
    hit_at_5: bool = False
    hit_at_10: bool = False
    reciprocal_rank: float = 0.0

    # Answer
    answer: str = ""
    answer_error: str = ""

    # Judge scores (None = not judged)
    judge_score: JudgeScore | None = None
    abstention_score: AbstentionScore | None = None

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        d: dict = {
            "question_id": self.question_id,
            "category": self.category,
            "question": self.question,
            "expected_files": self.expected_files,
            "abstain_expected": self.abstain_expected,
            "retrieved_files": self.retrieved_files[:5],
            "hit_at_5": self.hit_at_5,
            "hit_at_10": self.hit_at_10,
            "reciprocal_rank": self.reciprocal_rank,
            "answer": self.answer[:500] if self.answer else "",
            "answer_error": self.answer_error,
        }
        if self.judge_score:
            d["judge"] = {
                "groundedness": self.judge_score.groundedness,
                "relevance": self.judge_score.relevance,
                "correctness": self.judge_score.correctness,
                "citation_use": self.judge_score.citation_use,
                "total": self.judge_score.total,
                "percent": self.judge_score.percent,
                "grade": self.judge_score.grade,
                "reasoning": self.judge_score.reasoning,
            }
        if self.abstention_score:
            d["abstention"] = {
                "abstained": self.abstention_score.abstained,
                "hallucinated": self.abstention_score.hallucinated,
                "answer_preview": self.abstention_score.answer_preview,
            }
        return d


# ── Core eval function ────────────────────────────────────────────────────────

def run_quality_eval(
    repo_url: str,
    questions_file: Path = QUESTIONS_FILE,
    top_k: int = 10,
    mode: str = "hybrid",
    skip_judge: bool = False,
) -> list[QuestionResult]:
    """Run the full evaluation pipeline: retrieve → answer → judge.

    Args:
        repo_url: Indexed GitHub repo URL.
        questions_file: Path to questions.json.
        top_k: Chunks to retrieve per question.
        mode: Retrieval mode ('hybrid', 'vector', 'bm25').
        skip_judge: If True, skip the LLM judge step (cheaper/faster).

    Returns:
        List of QuestionResult objects.
    """
    settings = get_settings()
    owner, repo_name = parse_github_url(repo_url)

    # Build retrieval stack
    vector_store = VectorStore(
        chroma_dir=settings.chroma_dir,
        api_key=settings.openai_api_key,
        embedding_model=settings.embedding_model,
    )
    bm25_index = BM25Index(bm25_dir=settings.bm25_dir)
    retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_index=bm25_index,
        default_mode=settings.retrieval_mode,
        rrf_k=settings.rrf_k,
        dense_weight=settings.dense_weight,
        bm25_weight=settings.bm25_weight,
    )

    # Build judge
    judge = AnswerJudge(
        provider=settings.llm_provider,
        model=settings.resolved_llm_model,
        api_key=settings.active_api_key,
    )

    with open(questions_file) as f:
        data = json.load(f)

    results: list[QuestionResult] = []

    for q in track(data["questions"], description="Evaluating questions…"):
        qr = QuestionResult(
            question_id=q["id"],
            category=q["category"],
            question=q["question"],
            expected_files=q.get("expected_files", []),
            expected_keywords=q.get("expected_keywords", []),
            abstain_expected=q.get("abstain_expected", q["category"] == "unanswerable"),
        )

        # ── Step 1: Retrieve ─────────────────────────────────────────────────
        try:
            chunks = retriever.query(owner, repo_name, q["question"], top_k=top_k, mode=mode)
            qr.retrieved_files = [c.file_path for c in chunks]
        except Exception as exc:
            logger.error("Retrieval failed for %s: %s", q["id"], exc)
            results.append(qr)
            continue

        # Compute retrieval hit metrics (only for answerable questions)
        if not qr.abstain_expected:
            expected_set = set(qr.expected_files)
            for rank, chunk in enumerate(chunks, 1):
                if chunk.file_path in expected_set:
                    if rank <= 5:
                        qr.hit_at_5 = True
                    qr.hit_at_10 = True
                    if qr.reciprocal_rank == 0.0:
                        qr.reciprocal_rank = 1.0 / rank
                    break

        # ── Step 2: Generate answer ──────────────────────────────────────────
        context = build_context(chunks)
        prompt = build_prompt(q["question"], context)

        try:
            qr.answer = ask_llm(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                provider=settings.llm_provider,
                model=settings.resolved_llm_model,
                api_key=settings.active_api_key,
                temperature=0.0,
            )
        except Exception as exc:
            logger.error("LLM answer generation failed for %s: %s", q["id"], exc)
            qr.answer_error = str(exc)
            results.append(qr)
            continue

        # ── Step 3: Judge / abstention check ────────────────────────────────
        if qr.abstain_expected:
            # Heuristic abstention check (no LLM call)
            qr.abstention_score = judge.score_abstention(q["id"], qr.answer)
        elif not skip_judge:
            # LLM judge scoring
            qr.judge_score = judge.score_answer(
                question_id=q["id"],
                question=q["question"],
                context=context,
                answer=qr.answer,
                expected_keywords=q.get("expected_keywords", []),
            )

        results.append(qr)

    return results


# ── Display ───────────────────────────────────────────────────────────────────

def print_results(results: list[QuestionResult], mode: str) -> None:
    """Print evaluation results as formatted Rich tables."""
    answerable = [r for r in results if not r.abstain_expected]
    unanswerable = [r for r in results if r.abstain_expected]

    # ── Retrieval summary ────────────────────────────────────────────────────
    if answerable:
        hit5 = sum(1 for r in answerable if r.hit_at_5) / len(answerable)
        hit10 = sum(1 for r in answerable if r.hit_at_10) / len(answerable)
        mrr = sum(r.reciprocal_rank for r in answerable) / len(answerable)

        ret_table = Table(title=f"Retrieval Metrics ({mode.upper()})", show_header=True)
        ret_table.add_column("Metric", style="cyan")
        ret_table.add_column("Value", style="green")
        ret_table.add_row("Answerable questions", str(len(answerable)))
        ret_table.add_row("Hit@5", f"{hit5:.1%}")
        ret_table.add_row("Hit@10", f"{hit10:.1%}")
        ret_table.add_row("MRR", f"{mrr:.3f}")
        console.print(ret_table)

    # ── Answer quality summary ────────────────────────────────────────────────
    judged = [r for r in answerable if r.judge_score is not None]
    if judged:
        avg_total = sum(r.judge_score.total for r in judged) / len(judged)
        avg_ground = sum(r.judge_score.groundedness for r in judged) / len(judged)
        avg_relev = sum(r.judge_score.relevance for r in judged) / len(judged)
        avg_correct = sum(r.judge_score.correctness for r in judged) / len(judged)
        avg_cite = sum(r.judge_score.citation_use for r in judged) / len(judged)
        avg_pct = avg_total / 12 * 100

        q_table = Table(title="Answer Quality Metrics (LLM-as-Judge, max=3 per dimension)")
        q_table.add_column("Dimension", style="cyan")
        q_table.add_column("Avg Score", style="green")
        q_table.add_row("Groundedness", f"{avg_ground:.2f}/3")
        q_table.add_row("Relevance", f"{avg_relev:.2f}/3")
        q_table.add_row("Correctness", f"{avg_correct:.2f}/3")
        q_table.add_row("Citation Use", f"{avg_cite:.2f}/3")
        q_table.add_row("[bold]Overall[/bold]", f"[bold]{avg_total:.2f}/12 ({avg_pct:.1f}%)[/bold]")
        console.print(q_table)

    # ── Abstention summary ────────────────────────────────────────────────────
    scored_abs = [r for r in unanswerable if r.abstention_score is not None]
    if scored_abs:
        abstained_count = sum(1 for r in scored_abs if r.abstention_score.abstained)
        hallucinated_count = sum(1 for r in scored_abs if r.abstention_score.hallucinated)

        abs_table = Table(title="Abstention Metrics (Unanswerable Questions)")
        abs_table.add_column("Metric", style="cyan")
        abs_table.add_column("Value", style="green")
        abs_table.add_row("Unanswerable questions", str(len(scored_abs)))
        abs_table.add_row("Correctly abstained", f"{abstained_count}/{len(scored_abs)} ({abstained_count/len(scored_abs):.0%})")
        abs_table.add_row("Hallucinated (gave false answer)", f"{hallucinated_count}/{len(scored_abs)} ({hallucinated_count/len(scored_abs):.0%})")
        console.print(abs_table)

    # ── Per-question detail ───────────────────────────────────────────────────
    detail = Table(title="Per-Question Detail")
    detail.add_column("ID", style="cyan", no_wrap=True)
    detail.add_column("Cat.")
    detail.add_column("Hit@5")
    detail.add_column("RR", justify="right")
    detail.add_column("G", justify="right")
    detail.add_column("Rel", justify="right")
    detail.add_column("Cor", justify="right")
    detail.add_column("Cit", justify="right")
    detail.add_column("Tot", justify="right")
    detail.add_column("Abstained?")

    for r in results:
        if r.abstain_expected:
            abs_ok = r.abstention_score
            abs_str = (
                "[green]✓[/green]" if (abs_ok and abs_ok.abstained)
                else "[red]✗[/red]" if abs_ok
                else "[dim]N/A[/dim]"
            )
            detail.add_row(
                r.question_id, r.category, "N/A", "N/A",
                "N/A", "N/A", "N/A", "N/A", "N/A",
                abs_str,
            )
        else:
            h5 = "[green]✓[/green]" if r.hit_at_5 else "[red]✗[/red]"
            js = r.judge_score
            if js:
                g, rel, cor, cit, tot = (
                    str(js.groundedness), str(js.relevance),
                    str(js.correctness), str(js.citation_use),
                    f"{js.total}/12",
                )
            else:
                g = rel = cor = cit = tot = "[dim]—[/dim]"

            detail.add_row(
                r.question_id, r.category, h5, f"{r.reciprocal_rank:.2f}",
                g, rel, cor, cit, tot, "[dim]N/A[/dim]",
            )

    console.print(detail)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    """Run the quality evaluation."""
    parser = argparse.ArgumentParser(
        description="CodeLens Phase 7 — Answer Quality Evaluation"
    )
    parser.add_argument("--repo-url", required=True, help="Indexed GitHub repo URL")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "vector", "bm25"],
        default="hybrid",
        help="Retrieval mode (default: hybrid)",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        default=False,
        help="Skip LLM judge scoring (faster/cheaper — retrieval + answers only)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

    judge_note = "[dim](judge scoring disabled)[/dim]" if args.skip_judge else "[dim](with LLM-as-judge)[/dim]"
    console.print(Panel(
        f"[bold blue]CodeLens Quality Evaluation[/bold blue] {judge_note}\n"
        f"Repo:  {args.repo_url}\n"
        f"Mode:  {args.mode.upper()}",
        border_style="blue",
    ))

    t0 = time.time()
    results = run_quality_eval(
        repo_url=args.repo_url,
        mode=args.mode,
        skip_judge=args.skip_judge,
    )
    elapsed = round(time.time() - t0, 1)

    print_results(results, args.mode)
    console.print(f"\n[dim]Completed in {elapsed}s[/dim]")

    # Save results
    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    suffix = "no_judge" if args.skip_judge else "judged"
    output_file = results_dir / f"quality_{args.mode}_{suffix}.json"
    with open(output_file, "w") as f:
        json.dump(
            {
                "repo_url": args.repo_url,
                "mode": args.mode,
                "skip_judge": args.skip_judge,
                "elapsed_seconds": elapsed,
                "questions": [r.to_dict() for r in results],
            },
            f,
            indent=2,
        )
    console.print(f"[dim]Results saved → {output_file}[/dim]")


if __name__ == "__main__":
    main()
