RAG • ChromaDB + Local Llama 3.2 (3B) Streamlit App
===================================================

A minimal, **no-framework** Retrieval-Augmented Generation UI that lets you upload files, build a local Chroma vector index with **BAAI/bge-small-en-v1.5** embeddings, and answer questions using **Ollama** + **Llama 3.2 (3B)**. Everything runs locally.

Features
--------

*   📂 Drag-and-drop **PDF / DOCX / HTML / MD / TXT**.
    
*   ✂️ Configurable **chunk size** & **overlap**.
    
*   🔎 Fast semantic **retrieval** (top-K, optional file-type filter).
    
*   🧠 Local **LLM generation** via Ollama (llama3.2:3b by default).
    
*   🧾 Automatic, human-readable **citations** (title → file path).
    
*   🧰 One-click **(Re)Index**; auto-detects stale indexes.
    
*   🗃️ On-disk persistence in ./chromaDB.
    

Quickstart
----------

### 1) Prerequisites

*   **Python** 3.10+ (recommend a virtual environment)
    
*   **Ollama** installed and running locally
    
    *   ollama pull llama3.2:3b
        
    *   You can swap to a different local model later by editing generate().
        

> Optional (for GPU embeddings): install PyTorch with CUDA before sentence-transformers.

### 2) Install dependencies

` python -m venv .venv  source .venv/bin/activate    # Windows: .venv\Scripts\activate  pip install -U pip  pip install streamlit chromadb sentence-transformers ollama \              docx2txt beautifulsoup4 markdown pypdf   `

### 3) Run

`   streamlit run app.py   `

Open the URL Streamlit prints (usually [http://localhost:8501](http://localhost:8501)).

How to Use
----------

1.  **Upload documents** in the “Upload documents” section(or place them in the ./data folder beforehand).
    
2.  Click **(Re)Index** in the sidebar (first run will download the embedding model).
    
3.  In **Ask your corpus**, enter a question and press **Ask**.
    
4.  Review the **retrieved chunks** and the **grounded answer** with citations.
    

**Sidebar controls**

*   **Top-K (retrieval)**: number of chunks to feed the LLM.
    
*   **Chunk size / overlap (chars)**: controls chunking during indexing.
    
*   **Filter by file type**: restrict retrieval to a specific loader type.
    
*   **LLM temperature**: keep low (≈0.2) for factual answers.
    

Project Structure
-----------------
```       
    ├── rag.py
    ├── peek_chroma.py      # script to look at top n chunck infomation
    ├── data/               # your source files (created automatically)  
    └── chromaDB/           # Chroma index + .last_indexed marker (auto-created) 
```

What’s Inside (Architecture)
----------------------------

### Loaders

*   **PDF**: pypdf.PdfReader (text-based PDFs; image-only PDFs won’t OCR)
    
*   **DOCX**: docx2txt
    
*   **HTML/HTM**: BeautifulSoup to strip tags/scripts/styles
    
*   **MD/Markdown**: render to HTML with markdown then strip tags
    
*   **TXT**: plain text
    

Unsupported extensions are skipped gracefully.

### Chunking

*   Function: chunk\_text(t, max\_chars, overlap)
    
*   Default sliders: **size 1200**, **overlap 150** characters
    
*   Goal: balance **coherence** (big enough to stand alone) and **precision** (not too big to dilute embeddings)
    

### Embeddings & Index

*   **Model**: BAAI/bge-small-en-v1.5 via sentence-transformers
    
*   **Normalization**: enabled (normalize\_embeddings=True) for cosine search
    
*   **Vector store**: Chroma PersistentClient at ./chromaDB, collection name real\_docs
    
*   **Reindexing**: compares file mtimes to ./chromaDB/.last\_indexed
    

### Retrieval

*   Encodes the **query** and requests **top-K** nearest chunks from Chroma
    
*   Optional where={"filetype": } filter
    
*   Displays chunk metadata (title, path, last\_modified, chunk index) + a score (cosine **distance**; lower = closer)
    

### Prompting & Generation

*   Strict **system prompt**: _Use ONLY the provided context; otherwise say you don’t know; cite (title → file path)._
    
*   Builds a single prompt with ordered context blocks.
    
*   **LLM**: ollama.chat(model="llama3.2:3b", temperature=)
    

Configuration
-------------

Top of app.py:

```   
DATA_DIR     = pathlib.Path("./data")  
CHROMA_DIR   = "./chromaDB"  
COLLECTION   = "real_docs"  
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"   
```

Change **LLM** / decoding in generate():

``` 
resp = ollama.chat(model="llama3.2:3b",options={"temperature": temperature}  )   
```


Troubleshooting
---------------

*   **“Index appears stale or missing”**
    
    *   Click **(Re)Index**; first run downloads the embedding model.
        
*   **“No relevant context found.”**
    
    *   Broaden your question, increase **Top-K**, reindex, or check file types.
        
*   **Ollama errors (model not found / server not running)**
    
    *   Ensure ollama serve is running and ollama pull llama3.2:3b completed.
        
*   **Image-only PDFs return empty text**
    
    *   The app doesn’t OCR. Convert to text-based PDFs or add an OCR step upstream.
        
*   **Memory/latency issues while indexing**
    
    *   Reduce **chunk size** or index fewer files at once.
        

Security & Privacy
------------------

*   All documents and embeddings are stored **locally** under ./data and ./chromaDB.
    
*   The model runs locally via Ollama; no calls are made to external APIs by this app.
    
*   Always review retrieved context for sensitive content before sharing outputs.
    

Extending to “Advanced RAG” 
-------------------------------------------

This app is **basic RAG** by design. You can significantly improve quality by adding:

*   **Hybrid/ensemble retrieval** (dense + BM25) with **RRF** fusion
    
*   **Query rewriting** (multi-query, step-back)
    
*   **Parent–child / multi-vector indexing** (small match, big context)
    
*   **Reranking** (cross-encoder) & **MMR diversification**
    
*   **Contextual compression** (keep only the most relevant spans)
    
*   **Semantic/structure-aware chunking** & **self-querying filters**
    
*   **Prompt-injection safety**, **freshness filters**, caching & eval loops