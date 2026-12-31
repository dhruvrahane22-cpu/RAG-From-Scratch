"""Optional terminal-based entry point using the same RAG components as app.py."""

from generator import generate_answer
from vector_store import (
    DEFAULT_MIN_SIMILARITY,
    load_embedding_model,
    load_reranker_model,
    load_vector_data,
    search_documents,
)


def run_rag():
    print("=" * 60)
    print("LOCAL RAG DOCUMENT ASSISTANT")
    print("=" * 60)

    embeddings, texts, sources, pages, chunk_numbers = load_vector_data()
    embedding_model = load_embedding_model()
    reranker_model = load_reranker_model()
    print("\nRAG system is ready.")

    question = input("\nEnter a question about your PDFs: ").strip()
    if not question:
        print("Please enter a question.")
        return

    results = search_documents(
        query=question,
        model=embedding_model,
        embeddings=embeddings,
        texts=texts,
        sources=sources,
        pages=pages,
        chunk_numbers=chunk_numbers,
        top_k=3,
        candidate_k=12,
        min_similarity=DEFAULT_MIN_SIMILARITY,
        reranker_model=reranker_model,
    )

    if not results:
        print("No sufficiently similar document passages were found.")
        return

    print("\nRE-RANKED SOURCES")
    for rank, chunk in enumerate(results, start=1):
        print(
            f"\n{rank}. {chunk['source']} | Pages {chunk['page_range']} | "
            f"Cross-Encoder: {chunk['rerank_score']:.4f} | "
            f"Semantic: {chunk['semantic_score']:.4f}"
        )
        print(chunk["text"][:600])

    print("\nGENERATED ANSWER")
    print("=" * 60)
    print(generate_answer(question, results))


if __name__ == "__main__":
    try:
        run_rag()
    except Exception as error:
        print(f"\nRAG pipeline failed: {error}")
