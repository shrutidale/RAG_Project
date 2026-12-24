import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import TOP_K


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def evaluate_answer(answer: str, expected_answer: str, required_keywords: list[str]) -> dict:
    normalized_answer = normalize(answer)
    normalized_expected = normalize(expected_answer)
    matched_keywords = [
        keyword for keyword in required_keywords
        if normalize(keyword) in normalized_answer
    ]
    keyword_coverage = (
        len(matched_keywords) / len(required_keywords)
        if required_keywords else None
    )
    expected_answer_found = (
        bool(normalized_expected) and normalized_expected in normalized_answer
    )
    return {
        "keyword_coverage": keyword_coverage,
        "matched_keywords": matched_keywords,
        "expected_answer_found": expected_answer_found,
        "answer_match": expected_answer_found or (
            keyword_coverage is not None and keyword_coverage >= 0.8
        ),
    }


def chunk_key(source: str, chunk_index) -> tuple[str, str]:
    return str(source), str(chunk_index)


def load_cases(dataset_path: Path) -> list[dict]:
    suffix = dataset_path.suffix.lower()
    if suffix == ".json":
        with dataset_path.open("r", encoding="utf-8") as dataset_file:
            data = json.load(dataset_file)
        if not isinstance(data, list):
            raise ValueError("JSON evaluation dataset must be a list of case objects")
        return data

    if suffix == ".csv":
        with dataset_path.open("r", newline="", encoding="utf-8") as dataset_file:
            cases = []
            for row in csv.DictReader(dataset_file):
                case = dict(row)
                if case.get("required_keywords"):
                    case["required_keywords"] = [
                        item.strip()
                        for item in case["required_keywords"].split("|")
                        if item.strip()
                    ]
                else:
                    case["required_keywords"] = []
                if case.get("relevant_chunks"):
                    case["relevant_chunks"] = json.loads(case["relevant_chunks"])
                else:
                    case["relevant_chunks"] = []
                cases.append(case)
            return cases

    raise ValueError("Dataset must be a .json or .csv file")


def evaluate_cases(cases: list[dict], k: int, include_answers: bool) -> dict:
    from app.services.vector_store import vector_store

    rag = None
    if include_answers:
        from app.services.rag_service import rag_service
        rag = rag_service

    rows = []
    for case in cases:
        if "question" not in case:
            raise ValueError("Every evaluation case must contain 'question'")

        question = str(case["question"])
        retrieved = vector_store.search(question, top_k=k)
        relevant = {
            chunk_key(item["source"], item["chunk_index"])
            for item in case.get("relevant_chunks", [])
        }
        retrieved_keys = [
            chunk_key(item["source"], item["chunk_index"])
            for item in retrieved
        ]
        unique_retrieved = list(dict.fromkeys(retrieved_keys))
        relevant_retrieved = [key for key in unique_retrieved if key in relevant]

        reciprocal_rank = next(
            (1.0 / rank for rank, key in enumerate(unique_retrieved, start=1)
             if key in relevant),
            0.0,
        )

        answer = ""
        answer_result = {
            "keyword_coverage": None,
            "matched_keywords": [],
            "expected_answer_found": None,
            "answer_match": None,
        }
        if include_answers:
            try:
                answer = rag.ask_question(question).get("answer", "")
            except Exception as exc:
                answer = f"EVALUATION_ERROR: {exc}"
            answer_result = evaluate_answer(
                answer,
                str(case.get("expected_answer", "")),
                case.get("required_keywords", []),
            )

        rows.append({
            "id": case.get("id", ""),
            "question": question,
            "expected_answer": case.get("expected_answer", ""),
            "retrieved_chunks": [
                {"source": item["source"], "chunk_index": item["chunk_index"]}
                for item in retrieved
            ],
            "relevant_chunks": case.get("relevant_chunks", []),
            "precision_at_k": (
                len(relevant_retrieved) / len(unique_retrieved)
                if unique_retrieved else 0.0
            ),
            "recall_at_k": (
                len(relevant_retrieved) / len(relevant)
                if relevant else None
            ),
            "hit_at_k": 1 if relevant_retrieved else 0,
            "reciprocal_rank": reciprocal_rank,
            "answer": answer,
            **answer_result,
        })

    recall_values = [row["recall_at_k"] for row in rows if row["recall_at_k"] is not None]
    answer_matches = [
        1.0 if row["answer_match"] else 0.0
        for row in rows if row["answer_match"] is not None
    ]
    coverage_values = [
        row["keyword_coverage"] for row in rows
        if row["keyword_coverage"] is not None
    ]
    return {
        "k": k,
        "case_count": len(rows),
        "summary": {
            "precision_at_k": fmean(row["precision_at_k"] for row in rows) if rows else 0.0,
            "recall_at_k": fmean(recall_values) if recall_values else None,
            "hit_at_k": fmean(row["hit_at_k"] for row in rows) if rows else 0.0,
            "mrr": fmean(row["reciprocal_rank"] for row in rows) if rows else 0.0,
            "answer_match": fmean(answer_matches) if answer_matches else None,
            "answer_keyword_coverage": fmean(coverage_values) if coverage_values else None,
        },
        "rows": rows,
    }


def write_csv(report: dict, output_path: Path) -> None:
    fieldnames = [
        "id", "question", "expected_answer", "precision_at_k", "recall_at_k",
        "hit_at_k", "reciprocal_rank", "answer_match", "keyword_coverage", "answer",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["rows"]:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a dynamic RAG evaluation.")
    parser.add_argument("--dataset", required=True, help="Dynamic .json or .csv case file")
    parser.add_argument("--k", type=int, help="Top-K override; defaults to configured TOP_K")
    parser.add_argument("--json-output")
    parser.add_argument("--csv-output")
    parser.add_argument("--retrieval-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    k = args.k if args.k is not None else TOP_K
    if k < 1:
        raise ValueError("k must be at least 1")

    report = evaluate_cases(
        load_cases(Path(args.dataset)),
        k=k,
        include_answers=not args.retrieval_only,
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))

    if args.json_output:
        json_output = Path(args.json_output)
        json_output.parent.mkdir(parents=True, exist_ok=True)
        json_output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    if args.csv_output:
        csv_output = Path(args.csv_output)
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(report, csv_output)


if __name__ == "__main__":
    main()
