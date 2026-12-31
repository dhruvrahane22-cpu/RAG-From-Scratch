import torch
from sentence_transformers import SentenceTransformer

# Check GPU availability
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Selected device:", device)

# Load embedding model directly into D drive cache
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    cache_folder=r"D:\AI-Models\HuggingFace\sentence-transformers",
    device=device
)

print("Embedding model loaded successfully!")

# Sample sentences
sentences = [
    "Retrieval-Augmented Generation retrieves relevant documents.",
    "Large Language Models generate answers using context."
]

# Convert sentences into numerical vectors
embeddings = model.encode(
    sentences,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("\nEmbedding results:")
print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)
print("Model device:", model.device)

print("\nFirst sentence vector (first 10 values):")
print(embeddings[0][:10])