"""Create and save embeddings for PDFs stored in data/documents."""

from pathlib import Path

import numpy as np

from document_loader import load_documents
from text_chunker import create_document_chunks
from vector_store import load_embedding_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "chunk_embeddings.npz"


def generate_embeddings(model, chunks, show_progress_bar=True):
    """Convert document chunks into normalized sentence embeddings."""
    if not chunks:
        raise ValueError("No document chunks available.")

    texts = [chunk["text"] for chunk in chunks]
    print(f"\nGenerating embeddings for {len(texts)} chunk(s)...")
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(chunks):
        raise RuntimeError("Embedding generation returned an unexpected shape.")
    return vectors


def save_embeddings(chunks, embeddings, output_file=OUTPUT_FILE):
    """Save vectors, text, and citation metadata in one compressed file."""
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk count and embedding count do not match.")

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_file,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        texts=np.asarray([chunk["text"] for chunk in chunks]),
        sources=np.asarray([chunk["metadata"]["source"] for chunk in chunks]),
        pages=np.asarray([chunk["metadata"]["page"] for chunk in chunks]),
        page_ends=np.asarray([chunk["metadata"]["page_end"] for chunk in chunks]),
        page_ranges=np.asarray([chunk["metadata"]["page_range"] for chunk in chunks]),
        chunk_numbers=np.asarray([chunk["metadata"]["chunk_number"] for chunk in chunks]),
    )
    print(f"Saved embeddings to: {output_file}")
    return output_file


def build_embedding_store():
    pages = load_documents()
    if not pages:
        raise ValueError("No PDF text was extracted from data/documents.")

    chunks = create_document_chunks(pages)
    if not chunks:
        raise ValueError("No chunks were created from the uploaded PDFs.")

    model = load_embedding_model()
    vectors = generate_embeddings(model, chunks)
    save_embeddings(chunks, vectors)
    print(f"\nCompleted: {len(pages)} pages, {len(chunks)} chunks, {vectors.shape[1]} dimensions.")


if __name__ == "__main__":
    build_embedding_store()
