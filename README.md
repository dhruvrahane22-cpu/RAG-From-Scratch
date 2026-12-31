# Local RAG Assistant — Semantic Retrieval + Re-ranking

A local Retrieval-Augmented Generation application that lets you upload PDF documents, ask questions, and receive answers grounded in the uploaded content.

This project goes beyond basic semantic retrieval by using a **two-stage retrieval pipeline**:

1. **Semantic retrieval:** `all-MiniLM-L6-v2` embeds the question and document chunks. Cosine similarity finds a shortlist of candidate passages.
2. **Cross-Encoder re-ranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` reads the question and each candidate passage together, then re-orders the shortlist by relevance.
3. **Answer generation:** Qwen 2.5 3B (through Ollama) generates an answer using the re-ranked passages.
4. **Source citations:** Python attaches the verified PDF filenames and page ranges to the answer.

The project uses **semantic vector retrieval only**. It does not require LangChain, paid APIs, or a cloud vector database.

## Main features

- Upload and process multiple text-based PDFs.
- Preserve the source filename and page range of each text chunk.
- Split documents into 300-word chunks with 50-word overlap.
- Generate local sentence embeddings.
- Retrieve a shortlist using cosine similarity.
- Re-rank the shortlist using a local Cross-Encoder.
- Generate grounded answers with Qwen 2.5 3B through Ollama.
- Rewrite follow-up questions using conversation context.
- Display retrieved passages, semantic scores, Cross-Encoder scores, and source citations.
- Evaluate semantic ranking against semantic retrieval plus re-ranking using Precision@K, Recall@K, and MRR.
- Run either the Streamlit interface or an optional terminal pipeline.

## Project structure

```text
RAG-Semantic-Rerank-Project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── document_loader.py
│   ├── text_chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── generator.py
│   ├── rag_pipeline.py
│   └── evaluate_retrieval.py
├── data/
│   ├── documents/          # Add your PDFs here for CLI preprocessing
│   └── processed/          # Saved embeddings are created here
├── evaluation/
│   └── questions.csv
└── outputs/
    └── evaluation/         # Evaluation CSV files are created here
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Ollama
- Qwen 2.5 3B in Ollama
- Internet access for the first Python package and model downloads
- A CUDA-compatible GPU is optional; CPU is supported

## Setup on Windows

Open PowerShell in this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install Ollama and download the local answer-generation model:

```powershell
ollama pull qwen2.5:3b
```

Make sure Ollama is running before asking questions. The embedding and Cross-Encoder models download from Hugging Face the first time they are loaded. Model files are not included in this repository.

### Keep model downloads on D: (optional)

The code defaults its Hugging Face cache to `D:\AI-Models\HuggingFace`. To choose another location, set `HF_HOME` before running the app:

```powershell
$env:HF_HOME = "D:\AI-Models\HuggingFace"
```

If you already have a working CUDA-enabled PyTorch installation, do not reinstall PyTorch unnecessarily. Otherwise, install the PyTorch build appropriate for your computer before installing the remaining requirements.

## Run the Streamlit app

From the project root:

```powershell
streamlit run .\app.py
```

Upload one or more PDFs in the sidebar and select **Process Documents**. Ask questions in the chat box after processing finishes.

The first question may take longer because the Cross-Encoder model is loaded and cached locally. Later questions reuse the loaded model during that app session.

## Optional: create a reusable embedding file

The Streamlit app embeds uploaded files in memory. For the separate terminal workflow, place PDFs in `data/documents` and run:

```powershell
python .\src\embeddings.py
```

This saves `data/processed/chunk_embeddings.npz` with embeddings, chunk text, document names, page ranges, and chunk numbers.

Then run the terminal RAG pipeline:

```powershell
python .\src\rag_pipeline.py
```

The terminal pipeline uses the same semantic retrieval, Cross-Encoder re-ranking, and Qwen answer-generation modules as the Streamlit app.

## Evaluate the retrieval re-ranker

The evaluation script compares the original cosine-similarity ranking with the re-ranked order over the same semantic candidate shortlist.

1. Add the PDFs used for evaluation to `data/documents`.
2. Run `python .\src\embeddings.py` to build the saved embedding file.
3. Edit `evaluation/questions.csv` and keep only questions supported by your PDFs.
4. Open `src/evaluate_retrieval.py` and leave `MODE = "prepare"`. Run:

   ```powershell
   python .\src\evaluate_retrieval.py
   ```

5. Open `outputs/evaluation/reranking_candidates_to_label.csv`. Fill the `relevant` column for every row: use `1` when that passage is relevant to the question and `0` when it is not.
6. Change `MODE = "evaluate"` in `src/evaluate_retrieval.py` and run the command again.

The script reports Precision@3, Recall@3, and MRR for semantic ranking and semantic ranking plus re-ranking. **Recall@3 is calculated within the labelled candidate shortlist**, not across every chunk in the complete document collection. Judge relevance carefully; the metrics are only as reliable as the labels.

## How the main files work

| File | Purpose |
|---|---|
| `app.py` | Blue Streamlit interface and interactive RAG workflow |
| `document_loader.py` | Extracts PDF text and preserves page metadata |
| `text_chunker.py` | Creates overlapping text chunks |
| `embeddings.py` | Generates embeddings and optionally saves them for terminal use |
| `vector_store.py` | Semantic cosine retrieval and Cross-Encoder re-ranking |
| `generator.py` | Follow-up question rewriting, Qwen generation, and citations |
| `rag_pipeline.py` | Optional terminal version of the RAG workflow |
| `evaluate_retrieval.py` | Compares semantic ranking with the re-ranked candidate order |

## Models

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Re-ranking model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Answer-generation model: `qwen2.5:3b` through Ollama

The Cross-Encoder score is a ranking score, **not a probability**. Cosine similarity is used to select candidates; the Cross-Encoder score is used to order those candidates.

## Limitations and privacy

- Scanned/image-only PDFs are not supported because OCR is not included.
- Answer quality depends on the extracted text and the quality of retrieved passages.
- Local model inference can be slower on CPU, especially when many candidate passages are re-ranked.
- PDFs uploaded to the local Streamlit app are processed in memory. Do not deploy the app publicly with sensitive documents unless you have reviewed the hosting environment and its data handling.
- Always verify important answers against the cited PDF pages.
