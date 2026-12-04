"""Run a small source-level and model-judged evaluation of the RAG pipeline.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --dataset data/evaluations/qa_dataset.json

The evaluation calls the configured chat provider for answers and rubric
judgments. Each run is saved under data/evaluations/runs/ as JSON.
"""

import argparse
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.chat_history import InMemoryChatMessageHistory  # noqa: E402
from llm_client import get_chat_model  # noqa: E402
from src.rag_pipeline import answer_question, load_pipeline  # noqa: E402

logger = logging.getLogger("rag_evaluation")

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful evaluator of a document-grounded question-answering system. "
            "Score each criterion from 1 (poor) to 5 (excellent). Use only the supplied "
            "question, reference answer, retrieved context, and generated answer. "
            "Faithfulness measures whether factual claims in the answer are supported by "
            "the context; unsupported claims lower the score. Relevance measures whether "
            "the answer directly addresses the question without unnecessary material. "
            "Correctness measures agreement with the reference answer; for an unanswerable "
            "question, a clear abstention is correct. Return only valid JSON in this shape: "
            '{{"faithfulness":{{"score":1,"reason":"..."}},'
            '"relevance":{{"score":1,"reason":"..."}},'
            '"correctness":{{"score":1,"reason":"..."}}}}. '
            "Do not award a high faithfulness score merely because an answer matches the reference."
        ),
        (
            "human",
            "Question:\n{question}\n\nReference answer:\n{reference_answer}\n\n"
            "Retrieved context:\n{context}\n\nGenerated answer:\n{answer}",
        ),
    ]
)

METRICS = ("faithfulness", "relevance", "correctness")


def _source_filename(source_label: str) -> str:
    """Normalize labels such as 'file.pdf - Page 2' to their filename."""
    filename = Path(source_label.split(" - Page ", 1)[0].split(" - Section:", 1)[0]).name
    return filename.lower()


def _parse_judgment(raw: str) -> Dict[str, Dict[str, Any]]:
    """Parse and validate the judge's JSON response, including fenced JSON."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Judge response did not contain a JSON object")
    payload = json.loads(cleaned[start : end + 1])

    scores: Dict[str, Dict[str, Any]] = {}
    for metric in METRICS:
        entry = payload[metric]
        score = int(entry["score"])
        if not 1 <= score <= 5:
            raise ValueError(f"Judge returned an invalid {metric} score: {score}")
        scores[metric] = {
            "score": score,
            "normalized": round(score / 5, 3),
            "reason": str(entry.get("reason", "")),
        }
    return scores


def _judge_answer(question: str, reference: str, context: str, answer: str) -> Dict[str, Any]:
    chain = JUDGE_PROMPT | get_chat_model() | StrOutputParser()
    raw = chain.invoke(
        {
            "question": question,
            "reference_answer": reference,
            "context": context or "(No retrieved context)",
            "answer": answer,
        }
    )
    return _parse_judgment(raw)


def _retrieval_metrics(
    expected_sources: Set[str], retrieved_source_labels: List[str]
) -> Dict[str, Any]:
    retrieved_sources = {_source_filename(label) for label in retrieved_source_labels}
    hits = expected_sources & retrieved_sources

    # For unanswerable examples, recall has no denominator. Precision is 1 only
    # when retrieval returns no source, and 0 if it returns any source.
    if not expected_sources:
        precision = 1.0 if not retrieved_sources else 0.0
        recall: Optional[float] = None
    else:
        precision = len(hits) / len(retrieved_sources) if retrieved_sources else 0.0
        recall = len(hits) / len(expected_sources)

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3) if recall is not None else None,
        "expected_sources": sorted(expected_sources),
        "retrieved_sources": sorted(retrieved_sources),
        "source_hits": sorted(hits),
    }


def _average(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 3) if values else None


def run_evaluation(dataset_path: Path, output_dir: Path) -> Path:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("The evaluation dataset must be a non-empty JSON array.")

    for item in dataset:
        for field in ("id", "question", "expected_answer", "expected_sources"):
            if field not in item:
                raise ValueError(f"Dataset item is missing required field '{field}': {item}")

    pipeline = load_pipeline()
    results: List[Dict[str, Any]] = []
    logger.info("Evaluating %d questions from %s", len(dataset), dataset_path)

    for number, item in enumerate(dataset, start=1):
        question = item["question"]
        logger.info("[%d/%d] %s", number, len(dataset), item["id"])

        # Each benchmark item starts with empty history so results do not depend
        # on the order of questions in the dataset.
        response = answer_question(
            question,
            pipeline,
            InMemoryChatMessageHistory(),
            include_context=True,
        )
        retrieval = _retrieval_metrics(
            {str(source).lower() for source in item["expected_sources"]},
            [chunk["source"] for chunk in response["debug"]["retrieved"]],
        )

        judge: Optional[Dict[str, Any]]
        judge_error: Optional[str] = None
        try:
            judge = _judge_answer(
                question,
                item["expected_answer"],
                response["context"],
                response["answer"],
            )
        except Exception as error:
            logger.exception("Judge failed for %s", item["id"])
            judge = None
            judge_error = str(error)

        results.append(
            {
                "id": item["id"],
                "question": question,
                "expected_answer": item["expected_answer"],
                "answer": response["answer"],
                "retrieval": retrieval,
                "answer_quality": judge,
                "judge_error": judge_error,
                "sources": response["sources"],
                "context": response["context"],
            }
        )

    retrieval_rows = [row["retrieval"] for row in results]
    recall_values = [row["recall"] for row in retrieval_rows if row["recall"] is not None]
    judged = [row["answer_quality"] for row in results if row["answer_quality"] is not None]
    summary = {
        "questions": len(results),
        "judged_questions": len(judged),
        "retrieval_precision_by_source": _average([row["precision"] for row in retrieval_rows]),
        "retrieval_recall_by_source": _average(recall_values),
        "answer_quality_1_to_5": {
            metric: _average([row[metric]["score"] for row in judged])
            for metric in METRICS
        },
        "answer_quality_normalized_0_to_1": {
            metric: _average([row[metric]["normalized"] for row in judged])
            for metric in METRICS
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"evaluation_{timestamp}.json"
    output_path.write_text(
        json.dumps(
            {
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "dataset": str(dataset_path),
                "metrics_note": (
                    "Precision and recall are macro-averaged at unique source-file level; "
                    "recall excludes unanswerable examples. Answer-quality scores are "
                    "LLM-judge ratings from 1 to 5; review the per-item reasons."
                ),
                "summary": summary,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nDetailed results: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answer quality.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=config.EVALUATION_DIR / "qa_dataset.json",
        help="JSON question set (defaults to data/evaluations/qa_dataset.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.EVALUATION_DIR / "runs",
        help="Folder for timestamped evaluation results",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.dataset.exists():
        parser.error(f"Dataset not found: {args.dataset}")
    run_evaluation(args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
