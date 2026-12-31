# RAG From Scratch — Local Document Assistant

A local Retrieval-Augmented Generation (RAG) application that allows users
to upload PDF documents, ask questions in natural language, and receive
answers grounded in the uploaded content.

The project combines semantic retrieval, Cross-Encoder re-ranking, and
local Large Language Model (LLM) generation to improve the relevance
of retrieved information.

## Project Overview

This project implements a two-stage retrieval pipeline:

1. Semantic Retrieval
   - Uses all-MiniLM-L6-v2 to generate document and query embeddings.
   - Uses cosine similarity to retrieve relevant document chunks.

2. Cross-Encoder Re-ranking
   - Uses cross-encoder/ms-marco-MiniLM-L-6-v2.
   - Re-evaluates the retrieved passages against the question.
   - Reorders the candidate passages based on relevance.

3. Answer Generation
   - Uses Qwen 2.5 3B through Ollama.
   - Generates answers using the retrieved document context.

4. Source Attribution
   - Displays the source PDF name.
   - Preserves document page ranges.
   - Shows retrieved passages and their relevance scores.

The system uses semantic retrieval only. BM25 keyword search and
LangChain are not used.

## Application Screenshots

### Document Assistant Interface

![RAG Application](screenshots/app_overview.png)

### Document Question Answering

![RAG Response](screenshots/rag_response.png)

## Key Features

- Upload and process multiple PDF documents.
- Extract text while preserving page information.
- Split documents into overlapping text chunks.
- Generate embeddings locally.
- Retrieve relevant passages using cosine similarity.
- Re-rank retrieved passages using a Cross-Encoder.
- Generate document-grounded answers using Qwen.
- Support conversational follow-up questions.
- Display source documents and page-level citations.
- Evaluate semantic retrieval against semantic retrieval
  with Cross-Encoder re-ranking.
- Run through a Streamlit interface or an optional terminal pipeline.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Embedding Model | all-MiniLM-L6-v2 |
| Retrieval Method | Cosine Similarity |
| Re-ranking Model | MS MARCO MiniLM Cross-Encoder |
| Language Model | Qwen 2.5 3B |
| Local LLM Runtime | Ollama |
| Deep Learning | PyTorch |
| Numerical Processing | NumPy |
| PDF Processing | PyPDF |
| Model Framework | Sentence Transformers |

## System Architecture

PDF Documents
      |
      v
Text Extraction
      |
      v
Text Chunking
(300 words, 50 words overlap)
      |
      v
Embedding Generation
      |
      v
Semantic Retrieval
(Cosine Similarity)
      |
      v
Candidate Passages
      |
      v
Cross-Encoder Re-ranking
      |
      v
Top Relevant Passages
      |
      v
Qwen 2.5 3B
      |
      v
Grounded Answer with Citations

## Project Structure

RAG-From-Scratch/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- test_embeddings.py
|
|-- src/
|   |-- __init__.py
|   |-- document_loader.py
|   |-- text_chunker.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- generator.py
|   |-- rag_pipeline.py
|   |-- evaluate_retrieval.py
|
|-- outputs/
|   |-- evaluation/
|
The data/ and evaluation/ folders are created locally when required.
They are not included with the uploaded PDF documents or generated
embedding files.

## Requirements

- Python 3.10 or newer
- Ollama
- Qwen 2.5 3B
- Internet connection for initial package and model downloads
- CUDA-compatible GPU is optional; CPU execution is supported.

## Installation and Setup

### 1. Clone the repository

git clone https://github.com/dhruvrahane22-cpu/RAG-From-Scratch.git

cd RAG-From-Scratch

### 2. Create a virtual environment

py -m venv .venv

### 3. Activate the environment

Windows:

.\.venv\Scripts\Activate.ps1

If PowerShell blocks activation, run:

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

Then activate the environment again.

### 4. Install dependencies

python -m pip install --upgrade pip

pip install -r requirements.txt

### 5. Install Ollama and download Qwen

ollama pull qwen2.5:3b

Make sure Ollama is running before using the application.

The embedding and Cross-Encoder models are downloaded from Hugging Face
when first loaded. Model files are not included in this repository.

## Running the Application

From the project root, run:

streamlit run app.py

Open the local address displayed in the terminal.

Upload one or more PDF documents using the sidebar and click
Process Documents.

Once processing is complete, enter questions in the chat interface.

The first question can take longer because the Cross-Encoder model
is loaded and cached. Subsequent questions reuse the loaded model.

## Retrieval Evaluation

The project includes an evaluation script to compare:

- Semantic retrieval
- Semantic retrieval followed by Cross-Encoder re-ranking

The evaluation uses:

- Precision@3
- Recall@3
- Mean Reciprocal Rank (MRR)

### Evaluation Steps

1. Create a local data/documents folder.
2. Add the PDF documents used for evaluation.
3. Generate embeddings:

   python .\src\embeddings.py

4. Create an evaluation/questions.csv file with these columns:

   question_id,question
   Q01,What is a Python dictionary?
   Q02,What is a Neo4j node?

5. Open src/evaluate_retrieval.py and keep MODE = "prepare".

6. Run:

   python .\src\evaluate_retrieval.py

7. Open the generated file:

   outputs/evaluation/reranking_candidates_to_label.csv

8. Manually label each candidate passage:
   - 1 = Relevant
   - 0 = Not relevant

9. Change MODE = "evaluate" in src/evaluate_retrieval.py.

10. Run the evaluation script again.

The evaluation produces Precision@3, Recall@3, and MRR
for both semantic retrieval and the re-ranked results.

Note: Recall@3 is measured within the labelled semantic candidate
pool, not across every chunk in the complete document collection.
Evaluation quality depends on the relevance labels.

## Main Python Files

| File | Purpose |
|---|---|
| app.py | Streamlit application and RAG workflow |
| document_loader.py | Extracts PDF text and page metadata |
| text_chunker.py | Creates overlapping text chunks |
| embeddings.py | Generates and saves document embeddings |
| vector_store.py | Semantic retrieval and Cross-Encoder re-ranking |
| generator.py | Follow-up question handling, Qwen generation and citations |
| rag_pipeline.py | Optional terminal-based RAG pipeline |
| evaluate_retrieval.py | Compares retrieval rankings |
| test_embeddings.py | Embedding-related testing |

## Models Used

Embedding Model:
sentence-transformers/all-MiniLM-L6-v2

Re-ranking Model:
cross-encoder/ms-marco-MiniLM-L-6-v2

Answer Generation Model:
qwen2.5:3b

The Cross-Encoder score is a ranking score, not a probability.
Cosine similarity selects candidate passages, and the Cross-Encoder
reorders those candidates.

## Limitations

- Scanned or image-only PDFs are not supported because OCR is not included.
- Answer quality depends on the quality of document extraction
  and retrieved passages.
- Local model inference may take longer on CPU.
- The first model download requires an internet connection.
- Answers should be checked against the cited PDF pages.

## Privacy

The application is designed for local processing.

Uploaded documents are processed in the Streamlit application,
and the language model runs locally through Ollama.

PDF documents, generated embeddings, and model weights are not
included in this public repository.

## Author

Dhruva Rahane

GitHub:
https://github.com/dhruvrahane22-cpu