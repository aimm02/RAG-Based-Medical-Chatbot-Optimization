# Medical RAG Retrieval Benchmark: Chunk Size & Embedding Analysis

Comparative evaluation of **chunking granularity** (`256`, `512`, and `1024` tokens with `50`-token overlap) and **embedding models** (`BAAI/bge-small-en-v1.5` vs. `all-MiniLM-L6-v2`) for a clinical RAG chatbot prototype at **Klinik Umum Pratama Nusa Putra Farmedika** (Research Report II, Universitas Nusa Putra, 2026).

Automated retrieval evaluation is conducted using **RAGAS** (`context_recall` and `context_precision`) with a local **Llama 3.1** judge via Ollama (`temperature=0`), followed by a functional **Streamlit** chatbot prototype.

---

## Experimental Matrix & Results

Knowledge base documents were compiled from clinical references (NCBI, WHO, Kemenkes RI, Alodokter, Halodoc, Biofarma) covering common conditions (flu, diarrhea, headache, sore throat, gastritis, fever, common cold) and evaluated on a QA benchmark (`Pertanyaan`, `Jawaban`, `Sumber`).

### 1. Chunking Output (`RecursiveCharacterTextSplitter`, `chunk_overlap=50`)

| Chunk Size | Generated Chunks | Trade-off Observed |
| :---: | :---: | :--- |
| `256` | `429` | High granularity, higher fragmentation risk |
| `512` | `206` | Optimal semantic balance (selected standard) |
| `1024` | `108` | Lower index overhead, higher topic noise |

### 2. RAGAS Retrieval Evaluation

Mean score is computed as $\text{Average} = \frac{\text{Context Recall} + \text{Context Precision}}{2}$.

| Embedding Model | Chunk Size | Context Recall | Context Precision | Average Score |
| :--- | :---: | :---: | :---: | :---: |
| `BAAI/bge-small-en-v1.5` | `256` | `0.22` | `0.55` | `0.38` |
| `BAAI/bge-small-en-v1.5` | **`512`** | **`0.44`** | **`0.73`** | **`0.59`** *(rounded from 0.585)* |
| `BAAI/bge-small-en-v1.5` | `1024` | `0.15` | `0.58` | `0.36` |
| `all-MiniLM-L6-v2` | `256` | `0.60` | `0.48` | `0.27` *(reported table value)* |
| `all-MiniLM-L6-v2` | `512` | `0.16` | `0.66` | `0.41` |
| `all-MiniLM-L6-v2` | `1024` | `0.19` | `0.36` | `0.27` |

**Key Takeaway:** `BAAI/bge-small-en-v1.5` with `chunk_size=512` achieved the strongest retrieval precision (`0.73`) and overall average (`0.59`), outperforming the best `all-MiniLM-L6-v2` configuration (`0.41`).

---

## Pipeline Architecture

```mermaid
flowchart LR
    PDF[Dataset.pdf<br/>PyPDFLoader] --> SPLIT[RecursiveCharacterTextSplitter<br/>256 / 512 / 1024, overlap=50]
    SPLIT --> EMB[HuggingFaceEmbeddings<br/>BGE-Small vs. MiniLM-L6]
    EMB --> VDB[(ChromaDB<br/>Persisted Collections)]
    VDB --> EVAL[RAGAS Evaluator<br/>Ollama llama3.1, temp=0<br/>max_workers=1, timeout=1200s]
    VDB --> UI[Streamlit Prototype<br/>Clinic Consultation UI]
```

### Planned / Reference Module Layout
* `loading.py` — Loads PDF documents with `PyPDFLoader` and attaches `topic`, `source`, and `filename` metadata.
* `chunking.py` — Generates `256`, `512`, and `1024` token chunk sets.
* `embedding.py` — Initializes `BAAI/bge-small-en-v1.5` and `all-MiniLM-L6-v2`.
* `indexing.py` — Persists vector stores via `Chroma.from_documents`.
* `main_orchestrator.py` — Runs end-to-end loading, chunking, indexing, and evaluation.
* `ragas_evaluation.py` — Runs RAGAS evaluation with `RunConfig(timeout=1200, max_retries=3, max_workers=1)`.

---

## Quickstart

```bash
# 1. Ensure Ollama is running and pull the evaluator model
ollama pull llama3.1

# 2. Create virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Run the experiment orchestrator
python main_orchestrator.py

# 4. Launch the Streamlit prototype (using BGE-Small + 512 chunks)
streamlit run app.py
```

---

## Report Audit Notes & Limitations
* **Arithmetic & Table Discrepancies in Source PDF:** The report summary mentions `0.44` recall / `0.59` precision swapped relative to Section 3.9.2 and Table 3.3 (`Context Recall = 0.44`, `Context Precision = 0.73`, mean `0.585` $\rightarrow$ `0.59`). MiniLM-L6 (`256` and `1024`) arithmetic lines in Section 3.9.2 also contain typos in the original PDF; the table above preserves the reported values while flagging them for audit.
* **Generation Metrics Not Yet Measured:** Evaluation focused on retrieval (`Context Recall` and `Context Precision`); end-to-end generation metrics (`Faithfulness`, `Answer Relevancy`) and clinical safety guardrails remain future work.
* **Language Mismatch:** English embedding models (`bge-small-en-v1.5`, `all-MiniLM-L6-v2`) were evaluated on Indonesian clinical text; multilingual embeddings are recommended for production.