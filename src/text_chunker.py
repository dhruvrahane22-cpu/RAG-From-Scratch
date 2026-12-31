
from collections import defaultdict


# --------------------------------------------------
# CHUNKING CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

# Each new chunk starts 250 words after the previous one.
CHUNK_STEP = CHUNK_SIZE - CHUNK_OVERLAP


# --------------------------------------------------
# STEP 1: VALIDATE CONFIGURATION
# --------------------------------------------------

def validate_configuration(chunk_size, overlap):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )


# --------------------------------------------------
# STEP 2: CREATE CHUNKS
# --------------------------------------------------

def split_text_into_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """
    Split text into overlapping word-based chunks.

    Example:
    Chunk 1: Words 1-300
    Chunk 2: Words 251-550
    Chunk 3: Words 501-800
    """

    validate_configuration(chunk_size, overlap)

    words = text.split()

    if not words:
        return []

    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        # Avoid creating an unnecessary final overlap-only chunk.
        if start + chunk_size >= len(words):
            break

    return chunks


# --------------------------------------------------
# STEP 3: GROUP PAGES BY SOURCE DOCUMENT
# --------------------------------------------------

def create_document_chunks(
    pages,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """
    Combine pages belonging to the same PDF.

    Create larger chunks across page boundaries while
    preserving the source document and page range.
    """

    validate_configuration(chunk_size, overlap)

    documents = defaultdict(list)

    for page in pages:

        text = page.get("text", "").strip()
        metadata = page.get("metadata", {})

        source = metadata.get("source")
        page_number = metadata.get("page")

        if not source or page_number is None:
            raise ValueError(
                "Each page must contain source and page metadata."
            )

        if not text:
            continue

        # Preserve the page number of every word.
        words = text.split()

        for word in words:
            documents[source].append(
                (word, int(page_number))
            )

    all_chunks = []

    # Process each PDF independently.
    for source, word_records in documents.items():

        if not word_records:
            continue

        step = chunk_size - overlap
        chunk_number = 0

        for start in range(0, len(word_records), step):

            window = word_records[start:start + chunk_size]

            if not window:
                break

            chunk_words = [
                word for word, page_number in window
            ]

            page_start = window[0][1]
            page_end = window[-1][1]

            # Build a readable page reference.
            if page_start == page_end:
                page_range = str(page_start)
            else:
                page_range = f"{page_start}-{page_end}"

            chunk_number += 1

            chunk_data = {
                "text": " ".join(chunk_words),

                "metadata": {
                    "source": source,
                    "page": page_start,
                    "page_end": page_end,
                    "page_range": page_range,
                    "chunk_number": chunk_number,
                    "word_count": len(chunk_words)
                }
            }

            all_chunks.append(chunk_data)

            if start + chunk_size >= len(word_records):
                break

    return all_chunks


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    from document_loader import load_documents

    print("=" * 50)
    print("RAG IMPROVED TEXT CHUNKER")
    print("=" * 50)

    # Load extracted PDF pages.
    documents = load_documents()

    # Create larger document chunks.
    chunks = create_document_chunks(documents)

    print("\nCHUNKING SUMMARY")
    print("=" * 50)

    print("Total PDF pages:", len(documents))
    print("Total chunks:", len(chunks))
    print("Chunk size:", CHUNK_SIZE, "words")
    print("Chunk overlap:", CHUNK_OVERLAP, "words")

    # Display word-count statistics.
    if chunks:

        word_counts = [
            chunk["metadata"]["word_count"]
            for chunk in chunks
        ]

        print("Minimum chunk words:", min(word_counts))
        print("Maximum chunk words:", max(word_counts))
        print(
            "Average chunk words:",
            round(sum(word_counts) / len(word_counts), 2)
        )

    # Display the first three chunks.
    for index, chunk in enumerate(chunks[:3], start=1):

        metadata = chunk["metadata"]

        print(f"\nCHUNK {index}")
        print("-" * 50)

        print("Source:", metadata["source"])
        print("Pages:", metadata["page_range"])
        print("Chunk number:", metadata["chunk_number"])
        print("Word count:", metadata["word_count"])

        print("\nText preview:")
        print(chunk["text"][:500])

        print("-" * 50)

    print("\nIMPROVED CHUNKING COMPLETED!")
