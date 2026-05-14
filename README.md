# Patient Triage & Medical Literature Diagnostic Panel

CS 497/597 Final Project | Boise State University, Spring 2026  
Prabal Shrestha

---

## Overview

A multi-agent clinical decision-support system for differential diagnosis of autoimmune disorders (SLE vs Rheumatoid Arthritis). The system combines a LangGraph orchestration graph, a RAG pipeline over peer-reviewed medical literature, real-time tool calls to ClinicalTrials.gov and OpenFDA, and a human-in-the-loop physician review checkpoint.

---

## Architecture

```
Patient Free-Text Input
        |
   [Intake Agent]          <- gemini-3.1-flash-lite-preview (or Ollama gemma3:4b)
        |
  [RAG Retrieval]          <- ChromaDB + gemini-embedding-001
        |
   +----+----+
[Diag A]  [Diag B]         <- parallel, gemini-3.1-flash-lite-preview
   +----+----+
        |
  [Attending Agent]        <- gemini-3.1-flash-lite-preview
        |
 [Human Review]            <- LangGraph interrupt checkpoint
     |       |
  Approve  Reject -> Attending (revision loop, max 3)
     |
  [Tools Node]             <- ClinicalTrials.gov + OpenFDA
        |
  [Final Report]
```

**Agents:**

| Agent           | Role                                            | Model                          |
| --------------- | ----------------------------------------------- | ------------------------------ |
| Intake          | Parses narrative to structured symptoms JSON    | gemini-3.1-flash-lite-preview  |
| Diagnostician A | Primary diagnosis + supporting criteria         | gemini-3.1-flash-lite-preview  |
| Diagnostician B | Skeptic: challenges A, proposes alternative     | gemini-3.1-flash-lite-preview  |
| Attending       | Resolves debate, writes SOAP clinical note      | gemini-3.1-flash-lite-preview  |


**Non-serial pattern:** Diagnosticians A and B run in parallel (LangGraph fan-out). The Attending is hierarchical over both. The HITL loop creates an iterative feedback cycle.

---

## Setup

### 1. Clone and create environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and fill in your API keys
```

Required keys:

- `GOOGLE_API_KEY` - Google Gemini API key
- `ENTREZ_EMAIL` - Your email for NCBI Entrez (required by NCBI)

Optional:

- `LANGCHAIN_API_KEY` - LangSmith tracing (recommended)
- `LANGCHAIN_TRACING_V2=true` - Enable LangSmith

### 3. Build the knowledge base (one-time)

```bash
python scripts/build_corpus.py
```

This fetches ~20 PubMed abstracts on autoimmune disease and builds a local ChromaDB vector store in `vectorstore/`.

### 4. Run

**Streamlit web UI (recommended):**

```bash
streamlit run app.py
```

**CLI with built-in sample narrative:**

```bash
python main.py
```

**CLI with custom narrative:**

```bash
python main.py --narrative "Patient is a 45-year-old woman with 3 months of..."
```

---

## Using Ollama for the Intake Agent

To run the intake agent locally instead of via Gemini:

```bash
# In .env:
INTAKE_PROVIDER=ollama
OLLAMA_MODEL=gemma4:e4b
OLLAMA_BASE_URL=http://localhost:11434
```

Make sure Ollama is running and the model is pulled: `ollama pull gemma3:4b`

---

## Environment Variables


| Variable               | Required | Default                        | Description               |
| ---------------------- | -------- | ------------------------------ | ------------------------- |
| `GOOGLE_API_KEY`       | Yes      |                                | Google Gemini API key     |
| `ENTREZ_EMAIL`         | Yes      |                                | Email for NCBI Entrez API |
| `LANGCHAIN_API_KEY`    | No       |                                | LangSmith API key         |
| `LANGCHAIN_TRACING_V2` | No       | false                          | Enable LangSmith tracing  |
| `LANGCHAIN_PROJECT`    | No       | medical-diagnostic-panel       | LangSmith project name    |
| `INTAKE_MODEL`         | No       | gemini-3.1-flash-lite-preview  | Intake agent model        |
| `DIAGNOSTICIAN_MODEL`  | No       | gemini-3.1-flash-lite-preview  | Diagnostician model       |
| `ATTENDING_MODEL`      | No       | gemini-3.1-flash-lite-preview  | Attending agent model     |
| `INTAKE_PROVIDER`      | No       | gemini                         | `gemini` or `ollama`      |
| `OLLAMA_MODEL`         | No       | gemma3:4b                      | Ollama model name         |


---

## Project Structure

```
final-project/
├── app.py                      # Streamlit web UI
├── main.py                     # CLI entry point
├── requirements.txt
├── .env.example
├── scripts/
│   └── build_corpus.py         # One-time corpus fetch + vectorstore build
├── src/
│   ├── config.py               # All config / env var loading
│   ├── state.py                # LangGraph DiagnosticState TypedDict
│   ├── agents/
│   │   ├── intake_agent.py     # Parses patient narrative
│   │   ├── diagnostician_a.py  # Primary diagnosis agent
│   │   ├── diagnostician_b.py  # Skeptic agent
│   │   └── attending_agent.py  # Orchestrator / clinical note author
│   ├── rag/
│   │   ├── fetch_corpus.py     # NCBI Entrez PubMed fetcher
│   │   ├── build_vectorstore.py# ChromaDB build + load
│   │   └── retriever.py        # Runtime RAG retrieval node
│   ├── tools/
│   │   ├── clinical_trials.py  # ClinicalTrials.gov API tool
│   │   └── openfda.py          # OpenFDA drug adverse events tool
│   └── graph/
│       └── workflow.py         # LangGraph StateGraph definition
├── data/corpus/                # Fetched PubMed documents (auto-generated)
└── vectorstore/                # ChromaDB persist directory (auto-generated)
```

---

## Tech Stack


| Component            | Technology                                                         |
| -------------------- | ------------------------------------------------------------------ |
| Agent orchestration  | LangGraph (`StateGraph`, parallel fan-out, `interrupt`)            |
| LLMs                 | Google Gemini 3.1 Flash-Lite via `langchain-google-genai`          |
| Local LLM (optional) | Ollama (`langchain-ollama`)                                        |
| RAG pipeline         | LangChain + ChromaDB                                               |
| Embedding model      | Gemini `gemini-embedding-001`                                      |
| External tools       | `httpx` + LangChain `@tool` decorators                             |
| Corpus sourcing      | NCBI Entrez E-utilities (via BioPython)                            |
| Web UI               | Streamlit + fpdf2 (PDF export)                                     |
| Observability        | LangSmith                                                          |
| Language             | Python 3.11+                                                       |


---

## Attribution

- Medical literature fetched from PubMed via NCBI Entrez E-utilities (public API)
- ClinicalTrials.gov v2 REST API (public, no key required)
- OpenFDA Drug Adverse Events API (public, no key required)

