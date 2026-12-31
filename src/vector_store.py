"""Semantic retrieval and Cross-Encoder re-ranking for the local RAG app.

Retrieval is semantic-only: cosine similarity selects a candidate set. A local
Cross-Encoder then re-ranks those candidates for more precise context selection.
"""

import os
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_FILE = PROJECT_ROOT / "data" / "processed" / "chunk_embeddings.npz"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Keep model downloads on D: by default. An existing HF_HOME setting wins.
DEFAULT_HF_HOME = Path(r"D:\AI-Models\HuggingFace")
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
MODEL_CACHE = Path(
    os.environ.get(
        "SENTENCE_TRANSFORMERS_HOME",
        str(Path(os.environ["HF_HOME"]) / "sentence-transformers"),
    )
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_MIN_SIMILARITY = 0.25
DEFAULT_CANDIDATE_K = 12


def load_embedding_model():
    """Load the sentence embedding model used for semantic retrieval."""
    print("\nLoading embedding model...")
    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        cache_folder=str(MODEL_CACHE),
        device=DEVICE,
    )
    print(f"Embedding model ready on: {model.device}")
    return model


def load_reranker_model():
    """Load the local Cross-Encoder used to re-rank semantic candidates."""
    print("\nLoading Cross-Encoder re-ranker...")
    model = CrossEncoder(
        RERANKER_MODEL_NAME,
        max_length=512,
        device=DEVICE,
        cache_folder=str(MODEL_CACHE),
    )
    print(f"Cross-Encoder ready on: {DEVICE}")
    return model


def load_vector_data():
    """Load saved document embeddings and their source metadata."""
    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"Saved embeddings not found: {EMBEDDINGS_FILE}. Run embeddings.py first."
        )

    with np.load(EMBEDDINGS_FILE, allow_pickle=False) as data:
        required = {"embeddings", "texts", "sources", "chunk_numbers"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Embedding file is missing fields: {sorted(missing)}")

        if "page_ranges" in data.files:
            pages = data["page_ranges"].tolist()
        elif "pages" in data.files:
            pages = data["pages"].tolist()
        else:
            raise ValueError("Embedding file does not contain page metadata.")

        embeddings = data["embeddings"].astype(np.float32)
        texts = data["texts"].tolist()
        sources = data["sources"].tolist()
        chunk_numbers = data["chunk_numbers"].tolist()

    count = len(embeddings)
    if embeddings.ndim != 2 or not (
        len(texts) == len(sources) == len(pages) == len(chunk_numbers) == count
    ):
        raise ValueError("Embeddings and document metadata do not match.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding data contains invalid numeric values.")

    print(f"Loaded {count} document chunks ({embeddings.shape[1]} dimensions).")
    return embeddings, texts, sources, pages, chunk_numbers


def retrieve_semantic_candidates(
    query,
    model,
    embeddings,
    texts,
    sources,
    pages,
    chunk_numbers,
    candidate_k=DEFAULT_CANDIDATE_K,
    min_similarity=DEFAULT_MIN_SIMILARITY,
):
    """Return the top semantic candidates ranked by cosine similarity."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Please enter a question.")
    if not isinstance(candidate_k, int) or candidate_k < 1:
        raise ValueError("candidate_k must be a positive integer.")
    if not -1.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be between -1 and 1.")

    vectors = np.asarray(embeddings, dtype=np.float32)
    count = len(vectors)
    if count == 0:
        return []
    if vectors.ndim != 2:
        raise ValueError("Document embeddings must be a two-dimensional matrix.")
    if not (
        len(texts) == len(sources) == len(pages) == len(chunk_numbers) == count
    ):
        raise ValueError("Document vectors and metadata counts do not match.")
    if not np.isfinite(vectors).all():
        raise ValueError("Document embeddings contain invalid values.")

    query_vector = model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)[0]

    if vectors.shape[1] != len(query_vector):
        raise ValueError("Question and document embedding dimensions do not match.")

    # Normalize defensively so the dot product is cosine similarity.
    vector_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized_vectors = vectors / np.maximum(vector_norms, 1e-12)
    query_norm = max(float(np.linalg.norm(query_vector)), 1e-12)
    query_vector = query_vector / query_norm
    similarities = normalized_vectors @ query_vector

    eligible = np.flatnonzero(similarities >= min_similarity)
    if eligible.size == 0:
        return []

    ranked = eligible[np.argsort(similarities[eligible])[::-1]][:candidate_k]
    candidates = []
    for semantic_rank, index in enumerate(ranked, start=1):
        page_value = pages[index]
        candidates.append({
            "text": texts[index],
            "source": sources[index],
            "page": page_value,
            "page_range": page_value,
            "chunk_number": int(chunk_numbers[index]),
            "semantic_score": float(similarities[index]),
            "semantic_rank": semantic_rank,
        })
    return candidates


def rerank_candidates(query, candidates, reranker_model):
    """Reorder semantic candidates using Cross-Encoder relevance scores."""
    if not candidates:
        return []
    if reranker_model is None:
        raise ValueError("A Cross-Encoder model is required for re-ranking.")

    pairs = [(query, item["text"]) for item in candidates]
    scores = reranker_model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(scores) != len(candidates):
        raise RuntimeError("The re-ranker returned an unexpected number of scores.")
    if not np.isfinite(scores).all():
        raise RuntimeError("The re-ranker returned invalid scores.")

    reranked = []
    for item, score in zip(candidates, scores):
        result = dict(item)
        result["rerank_score"] = float(score)
        # Keep a generic score key for displaying the final ranking score.
        result["score"] = float(score)
        reranked.append(result)

    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    for final_rank, item in enumerate(reranked, start=1):
        item["final_rank"] = final_rank
    return reranked


def search_documents(
    query,
    model,
    embeddings,
    texts,
    sources,
    pages,
    chunk_numbers,
    top_k=3,
    min_similarity=DEFAULT_MIN_SIMILARITY,
    reranker_model=None,
    candidate_k=None,
):
    """Semantic candidate retrieval followed by Cross-Encoder re-ranking.

    The threshold applies to cosine similarity during candidate retrieval.
    The Cross-Encoder score is a ranking score, not a probability.
    """
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if candidate_k is None:
        candidate_k = max(DEFAULT_CANDIDATE_K, top_k * 4)
    candidate_k = max(candidate_k, top_k)

    candidates = retrieve_semantic_candidates(
        query=query,
        model=model,
        embeddings=embeddings,
        texts=texts,
        sources=sources,
        pages=pages,
        chunk_numbers=chunk_numbers,
        candidate_k=candidate_k,
        min_similarity=min_similarity,
    )
    if not candidates:
        return []

    # A missing reranker leaves a valid semantic-only fallback for CLI/testing.
    if reranker_model is None:
        return candidates[:top_k]

    return rerank_candidates(query, candidates, reranker_model)[:top_k]
