# Local RAG with ChromaDB and Llama 3.2

A minimal, framework-free Retrieval-Augmented Generation app that runs **entirely on your machine**. Upload documents, index them in a local vector database, and ask questions. Answers are grounded in your files and come with citations.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![ChromaDB](https://img.shields.io/badge/vector%20store-ChromaDB-orange)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20Llama%203.2%203B-black)

---

## Overview

Most RAG tutorials hide the mechanics behind large frameworks. This project wires the pieces together directly: **loaders → chunking → embeddings → vector search → prompt → local LLM**. Each step lives in plain, readable Python, so it works as both a usable tool and a reference for how RAG works.

No data leaves your computer: documents, embeddings and the model all stay local.

## Features

- **Many file types:** PDF, DOCX, HTML, Markdown and TXT, by drag and drop or from the `data/` folder.
- **Configurable chunking:** chunk size and overlap are set in the sidebar.
- **Semantic retrieval:** top-K search over `BAAI/bge-small-en-v1.5` embeddings, with an optional file-type filter.
- **Grounded answers:** the model is told to use only the retrieved context, and to say so when the answer isn't there.
- **Citations:** each answer cites the source title and file path.
- **Smart re-indexing:** a one-click **(Re)Index** that detects stale indexes by comparing file modification times.
- **Persistent index:** stored on disk in `./chromaDB`.
- **Transparent retrieval:** the retrieved chunks are shown with their metadata and cosine distance.

## Architecture

```
 Files (PDF / DOCX / HTML / MD / TXT)
          |
   [Loaders]  pypdf · docx2txt · BeautifulSoup · markdown
          |
   [Chunking]  size 1200 / overlap 150 (configurable)
          |
   [Embeddings]  bge-small-en-v1.5 (normalised)
          |
   [ChromaDB]  persistent collection "real_docs"
          |
 Question --> embed --> top-K nearest chunks
          |
   [Prompt]  strict "context only + cite sources" system prompt
          |
   [Ollama]  llama3.2:3b --> answer with citations
```

| Stage | Choice | Why |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | Small, fast and strong for retrieval. Normalised for cosine search. |
| Vector store | ChromaDB `PersistentClient` | Zero-config, on-disk, supports metadata filters. |
| LLM | Llama 3.2 3B via Ollama | Runs on a laptop. The model can be swapped in one line. |
| Re-indexing | File mtimes vs `.last_indexed` | Avoids re-embedding unchanged files. |

## Getting started

### Prerequisites

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- Pull the model once:

  ```bash
  ollama pull llama3.2:3b
  ```

### Install

```bash
git clone https://github.com/Gaurang111/RAGwithLlama.git
cd RAGwithLlama

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -U pip
pip install streamlit chromadb sentence-transformers ollama \
            docx2txt beautifulsoup4 markdown pypdf
```

For GPU-accelerated embeddings, install a CUDA build of PyTorch before `sentence-transformers`.

### Run

```bash
streamlit run rag.py
```

Open the URL Streamlit prints, usually <http://localhost:8501>.

## Usage

1. **Add documents** in the *Upload documents* section, or drop them into `./data` beforehand.
2. Click **(Re)Index** in the sidebar. The first run downloads the embedding model.
3. Type a question under **Ask your corpus** and press **Ask**.
4. Review the retrieved chunks and the answer with its citations.

| Sidebar control | Effect |
|---|---|
| Top-K | Number of chunks passed to the LLM. |
| Chunk size / overlap | Chunking applied at index time. |
| File-type filter | Restrict retrieval to one document type. |
| Temperature | Keep low (about 0.2) for factual answers. |

## Configuration

Constants at the top of `rag.py`:

```python
DATA_DIR        = pathlib.Path("./data")
CHROMA_DIR      = "./chromaDB"
COLLECTION      = "real_docs"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
```

To use a different local model, change the model name in `generate()`:

```python
resp = ollama.chat(model="llama3.2:3b", options={"temperature": temperature}, ...)
```

## Project structure

```
RAGwithLlama/
├── rag.py            # Streamlit app: loaders, chunking, indexing, retrieval, generation
├── peek_chroma.py    # Utility to inspect the top-N stored chunks
├── data/             # Your source documents
└── chromaDB/         # Persistent vector index (auto-created)
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Index appears stale or missing" | Click **(Re)Index**. The first run downloads the embedding model. |
| "No relevant context found" | Rephrase the question, raise Top-K, re-index, or check the file types. |
| Ollama errors | Make sure `ollama serve` is running and `ollama pull llama3.2:3b` has finished. |
| Empty text from a PDF | Image-only PDFs are not OCR'd. Use a text-based PDF or add an OCR step. |
| High memory or slow indexing | Reduce chunk size or index fewer files at a time. |

## Privacy

Documents and embeddings are stored locally in `./data` and `./chromaDB`, and the model runs locally through Ollama. The app makes no external API calls once the models are downloaded.

## Roadmap

This is intentionally a *basic* RAG pipeline. Natural next steps:

- Hybrid retrieval (dense + BM25) with reciprocal-rank fusion
- Query rewriting (multi-query, step-back)
- Parent–child indexing, reranking with a cross-encoder, and MMR diversification
- Contextual compression and semantic, structure-aware chunking
- OCR for scanned PDFs, plus an evaluation loop
