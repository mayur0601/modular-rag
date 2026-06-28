# Single Agentic RAG

A production-ready **Retrieval-Augmented Generation (RAG)** system built with FastAPI, LangGraph, and Google Gemini. Supports **Pinecone** and **Qdrant** as plug-and-play vector backends, with **LangSmith** tracing on the retrieval layer.

---

## Architecture

```
User Query
    │
    ▼
FastAPI  (/rag/query)
    │
    ▼
ModularRAGPipeline
    ├── Planner          → decomposes query into sub-questions (Gemini)
    ├── Retriever        → embeds query + searches vector store  ← LangSmith traced
    │     ├── EmbeddingsModule   (Gemini embedding-001, 1024-dim)
    │     └── VectorStore        (Pinecone  OR  Qdrant — set in .env)
    ├── Reranker         → LLM-based relevance scoring (Gemini)
    ├── ResponseGenerator → final answer synthesis (Gemini 2.5 Flash)
    └── Critic           → quality check loop, retries up to 3× (LangGraph)
```

---

## Features

| Feature | Detail |
|---|---|
| Plug-and-play vector DB | Switch Pinecone ↔ Qdrant with one `.env` line |
| Agentic loop | LangGraph critic retries until answer quality passes |
| LangSmith tracing | Every retrieval call traced: embed → search → score |
| REST API | FastAPI with `/ingest`, `/query`, `/health` endpoints |
| Multi-file ingestion | CSV and TXT files from the `knowledgebase/` folder |

---

## Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (package manager)
- A **Google AI** API key (for Gemini embeddings + LLM)
- A **Pinecone** or **Qdrant** account (or run Qdrant locally via Docker)
- A **LangSmith** account for tracing (optional but recommended)

---

## Setup

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd single-agentic-rag
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Configure environment

```bash
cp .env.example .env
```

Open `.env` and fill in your keys:

```env
GOOGLE_API_KEY=your-google-api-key

# Choose your backend
VECTOR_DB_BACKEND=pinecone       # or "qdrant"

# Pinecone (if using pinecone)
PC_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=your-index-name

# Qdrant (if using qdrant)
QDRANT_URL=http://localhost:6333  # or your Qdrant Cloud URL
QDRANT_API_KEY=your-qdrant-api-key
QDRANT_COLLECTION_NAME=rag-collection

# LangSmith (optional)
LANGSMITH_TRACING_V2=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=single-agentic-rag
```

### 4. (Optional) Run Qdrant locally via Docker

If `VECTOR_DB_BACKEND=qdrant` and you don't have Qdrant Cloud:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

---

## Running the API

```bash
uv run uvicorn main:app --reload --host 0.0.0.0 --port 8001
```

API docs available at: `http://localhost:8001/docs`

---

## API Endpoints

### Ingest documents

```bash
POST /rag/ingest
```

```bash
curl -X POST http://localhost:8001/rag/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_path": "knowledgebase/support_catalogue.csv"}'
```

Ingests a file into the active vector store. Supports `.csv` and `.txt` files. Run this once before querying.

### Query

```bash
POST /rag/query
```

```bash
curl -X POST http://localhost:8001/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I return a product?", "top_k": 3}'
```

**Response:**
```json
{
  "query": "How do I return a product?",
  "response": "You can return a product within 30 days...",
  "num_sources": 3,
  "avg_score": 0.82,
  "max_score": 0.91,
  "min_score": 0.74
}
```

### Health check

```bash
GET /rag/health
```

Returns active backend, model names, chunk config, and pipeline status.

---

## Switching Vector Backends

No code changes needed — just edit `.env` and restart:

```env
# Use Pinecone
VECTOR_DB_BACKEND=pinecone

# Use Qdrant
VECTOR_DB_BACKEND=qdrant
```

---

## Bulk Ingest

To ingest all files in the `knowledgebase/` folder at once:

```bash
uv run python ingest_all.py
```

---

## LangSmith Tracing

When `LANGSMITH_TRACING_V2=true`, every query generates a trace in your LangSmith project with three nested spans:

```
retrieve  [tagged: pinecone | qdrant]
├── embed_query        (latency of Gemini embedding call)
└── vector_store_search (latency + scores from vector DB)
```

View traces at [smith.langchain.com](https://smith.langchain.com) → your project → Tracing.

---

## Project Structure

```
├── main.py                          # FastAPI app entry point
├── routes/
│   └── rag_route.py                 # /ingest, /query, /health endpoints
├── modular_rag_pipeline.py          # Pipeline orchestrator (Pinecone)
├── modular_rag_pipeline_qdrant.py   # Pipeline orchestrator (Qdrant)
├── vector_store.py                  # Pinecone vector store
├── vector_store_qdrant.py           # Qdrant vector store
├── retriever.py                     # Retrieval logic + LangSmith tracing
├── embeddings_module.py             # Gemini embeddings
├── document_preprocessor.py        # Text chunking
├── reranker.py                      # LLM-based reranking
├── response_generator.py           # Answer generation
├── critic.py                        # Answer quality critic
├── planner.py                       # Query decomposition
├── agentic_rag.py                   # LangGraph agentic workflow
├── memory.py                        # Conversation history
├── ingest_all.py                    # Bulk ingestion script
├── knowledgebase/                   # Sample data (CSV/TXT files)
├── pyproject.toml                   # Dependencies
└── .env.example                     # Environment variable template
```

---

## Tech Stack

| Component | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| LLM | Google Gemini 2.5 Flash |
| Embeddings | Google Gemini embedding-001 (1024-dim) |
| Vector DB | Pinecone or Qdrant (configurable) |
| Agent framework | LangGraph |
| Tracing | LangSmith |
| Package manager | uv |
