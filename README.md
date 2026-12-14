# LawBuddy: AI Legal Guidance & Research Assistant

**LawBuddy** is a single-file (`app.py`) legal research and Q&A chatbot covering both the **Indian Penal Code (IPC 1860 & BNS 2023)** and **Indian Constitutional Law**. It combines fast semantic embeddings (`sentence-transformers/all-MiniLM-L6-v2`), structured statutory curation, hybrid category-routed FAISS retrieval, and an interactive Streamlit interface.

---

## Features

- **Unified Legal Corpus (`data/`)**:
  - `ipc_law.txt` — Indian Penal Code (1860) sections & commentary
  - `constitution_of_india.md` — Constitution of India (Preamble, Parts I–XXII, Articles & Schedules)
  - `bns_ipc_2023.md` — Bharatiya Nyaya Sanhita (IPC 2023)
- **Structured Categorization System**: Automatically classifies legal queries into domain (`Indian Penal Code` vs. `Constitutional Law`) and 10 legal topic categories using statutory rules + semantic category centroids, with category-aware FAISS retrieval.
- **Built-in Accuracy Evaluation (`--evaluate`)**: Measures domain classification accuracy, category routing accuracy, and Top-5 retrieval accuracy across IPC and Constitutional Law test queries.
- **Flexible Inference Modes**: Works immediately in **Retrieval-Only** mode (no API key required) or with **Together AI**, **OpenAI / Groq**, or **Ollama** OpenAI-compatible endpoints.

---

## Setup & Installation

### 1. Python Environment
Python **3.12** is recommended (`ray` and `unstructured` are no longer required).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Optional API Key (for LLM-synthesized answers)
LawBuddy works out of the box in **Retrieval-Only** mode without any API key. To enable LLM synthesis, set one of:

```powershell
# Together AI
$env:TOGETHER_API_KEY="Your-Together-API-Key"

# Or Groq / OpenAI
$env:GROQ_API_KEY="Your-Groq-API-Key"
```

---

## Running LawBuddy (Single File: `app.py`)

1. **Build the categorized FAISS knowledge base:**
   ```powershell
   .\.venv\Scripts\python.exe app.py --ingest
   ```

2. **Run the categorization & retrieval accuracy evaluation:**
   ```powershell
   .\.venv\Scripts\python.exe app.py --evaluate
   ```

3. **Launch the Streamlit web application:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
