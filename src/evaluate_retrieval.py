"""Compare semantic ranking with Cross-Encoder re-ranking.

This evaluates the re-ranking stage on a fixed semantic candidate pool. It does
not claim to measure recall over every chunk in the whole document collection.
"""

import csv
from collections import defaultdict
from pathlib import Path

from vector_store import (
    DEFAULT_CANDIDATE_K,
    load_embedding_model,
    load_reranker_model,
    load_vector_data,
    retrieve_semantic_candidates,
    rerank_candidates,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "questions.csv"
LABEL_FILE = PROJECT_ROOT / "outputs" / "evaluation" / "reranking_candidates_to_label.csv"
SUMMARY_FILE = PROJECT_ROOT / "outputs" / "evaluation" / "reranking_metrics.csv"

# Run once with MODE="prepare", label the CSV, then use MODE="evaluate".
MODE = "prepare"
TOP_K = 3
CANDIDATE_K = DEFAULT_CANDIDATE_K


def read_questions():
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(f"Questions file not found: {QUESTIONS_FILE}")
    with QUESTIONS_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    rows = [row for row in rows if row.get("question", "").strip()]
    if not rows:
        raise ValueError("No questions were found in evaluation/questions.csv.")
    return rows


def prepare_annotation_file():
    embeddings, texts, sources, pages, chunk_numbers = load_vector_data()
    embedding_model = load_embedding_model()
    reranker_model = load_reranker_model()
    questions = read_questions()

    output_rows = []
    for question_row in questions:
        question_id = question_row["question_id"].strip()
        question = question_row["question"].strip()

        candidates = retrieve_semantic_candidates(
            query=question,
            model=embedding_model,
            embeddings=embeddings,
            texts=texts,
            sources=sources,
            pages=pages,
            chunk_numbers=chunk_numbers,
            candidate_k=CANDIDATE_K,
            min_similarity=-1.0,
        )
        reranked = rerank_candidates(question, candidates, reranker_model)
        rerank_positions = {
            (item["source"], item["chunk_number"]): item["final_rank"]
            for item in reranked
        }
        rerank_scores = {
            (item["source"], item["chunk_number"]): item["rerank_score"]
            for item in reranked
        }

        for item in candidates:
            key = (item["source"], item["chunk_number"])
            output_rows.append({
                "question_id": question_id,
                "question": question,
                "source": item["source"],
                "page_range": item["page_range"],
                "chunk_number": item["chunk_number"],
                "semantic_rank": item["semantic_rank"],
                "reranked_rank": rerank_positions[key],
                "semantic_score": round(item["semantic_score"], 6),
                "reranker_score": round(rerank_scores[key], 6),
                "relevant": "",
                "text": item["text"],
            })

    LABEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id", "question", "source", "page_range", "chunk_number",
        "semantic_rank", "reranked_rank", "semantic_score", "reranker_score",
        "relevant", "text",
    ]
    with LABEL_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Created annotation file: {LABEL_FILE}")
    print(f"Questions: {len(questions)} | Candidate passages: {len(output_rows)}")
    print("Open the CSV and fill the 'relevant' column with 1 or 0 for every row.")
    print("1 = this passage is relevant to that question; 0 = it is not relevant.")
    print("Then set MODE = 'evaluate' in this file and run it again.")


def precision_at_k(ranked_items, relevant_keys, k):
    top_items = ranked_items[:k]
    if not top_items:
        return 0.0
    hits = sum(item["key"] in relevant_keys for item in top_items)
    return hits / k


def recall_at_k(ranked_items, relevant_keys, k):
    if not relevant_keys:
        return 0.0
    hits = sum(item["key"] in relevant_keys for item in ranked_items[:k])
    return hits / len(relevant_keys)


def reciprocal_rank(ranked_items, relevant_keys):
    for rank, item in enumerate(ranked_items, start=1):
        if item["key"] in relevant_keys:
            return 1.0 / rank
    return 0.0


def calculate_group_metrics(rows, rank_field):
    ranked = sorted(rows, key=lambda item: int(item[rank_field]))
    relevant = {
        (item["source"], int(item["chunk_number"]))
        for item in rows
        if str(item["relevant"]).strip() == "1"
    }
    normalized = [
        {
            "key": (item["source"], int(item["chunk_number"])),
            "rank": int(item[rank_field]),
        }
        for item in ranked
    ]
    return {
        "precision_at_3": precision_at_k(normalized, relevant, TOP_K),
        "recall_at_3": recall_at_k(normalized, relevant, TOP_K),
        "mrr": reciprocal_rank(normalized, relevant),
    }


def evaluate_labels():
    if not LABEL_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {LABEL_FILE}. Run with MODE='prepare' first."
        )

    with LABEL_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("The annotation file is empty.")

    invalid = [
        row for row in rows
        if str(row.get("relevant", "")).strip() not in {"0", "1"}
    ]
    if invalid:
        raise ValueError(
            f"{len(invalid)} row(s) still need a 0 or 1 in the 'relevant' column."
        )

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["question_id"]].append(row)

    results = []
    for question_id, question_rows in grouped.items():
        semantic = calculate_group_metrics(question_rows, "semantic_rank")
        reranked = calculate_group_metrics(question_rows, "reranked_rank")
        results.append({
            "question_id": question_id,
            "question": question_rows[0]["question"],
            "semantic_precision_at_3": semantic["precision_at_3"],
            "semantic_recall_at_3": semantic["recall_at_3"],
            "semantic_mrr": semantic["mrr"],
            "reranked_precision_at_3": reranked["precision_at_3"],
            "reranked_recall_at_3": reranked["recall_at_3"],
            "reranked_mrr": reranked["mrr"],
        })

    metric_fields = [
        "semantic_precision_at_3", "semantic_recall_at_3", "semantic_mrr",
        "reranked_precision_at_3", "reranked_recall_at_3", "reranked_mrr",
    ]
    average = {field: sum(row[field] for row in results) / len(results) for field in metric_fields}

    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nRETRIEVAL EVALUATION (MEAN ACROSS QUESTIONS)")
    print("Metric                         Semantic       Semantic + Re-ranker")
    print("-------------------------------------------------------------------")
    print(f"Precision@{TOP_K:<2}                  {average['semantic_precision_at_3']:.3f}          {average['reranked_precision_at_3']:.3f}")
    print(f"Recall@{TOP_K:<2}                     {average['semantic_recall_at_3']:.3f}          {average['reranked_recall_at_3']:.3f}")
    print(f"MRR                            {average['semantic_mrr']:.3f}          {average['reranked_mrr']:.3f}")
    print(f"\nPer-question results saved to: {SUMMARY_FILE}")
    print("Note: Recall@3 is measured within the labelled semantic candidate pool.")


if __name__ == "__main__":
    if MODE.lower() == "prepare":
        prepare_annotation_file()
    elif MODE.lower() == "evaluate":
        evaluate_labels()
    else:
        raise ValueError("MODE must be either 'prepare' or 'evaluate'.")
