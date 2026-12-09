# TenBitFlow AI Product Assistant

A locally hosted Retrieval-Augmented Generation (RAG) product assistant for **TenBitFlow**. It answers customer questions about TenBitFlow modules, screens, and workflows accurately without exposing internal file paths, raw chunks, or backend jargon, while supporting admin knowledge-base updates and website integration.

## Task Requirements & Delivery Mapping

| Requirement | Implementation in TenBitFlow AI Assistant |
| :--- | :--- |
| **Structured TenBitFlow knowledge base** | Modular Markdown product docs under `data/documents/` (`activity.md`, `attendance.md`, `dashboard.md`, `management_system.md`, `productive_timer.md`, `project.md`) indexed into a persistent **ChromaDB** collection (`tenbitflow_products`) using heading-aware chunking (`#` to `####`) and `all-MiniLM-L6-v2` embeddings. |
| **Fully functional RAG-based AI system** | End-to-end retrieval (`ProductRetriever`), grounded generation via **Ollama** (`qwen2.5:1.5b` in `generation/llm.py`), and intent/module routing (`TenbitflowAgent` in `agent/rag_agent.py`). |
| **Website-integrated AI chatbot** | Customer-ready **Streamlit** chat UI (`app.py`) plus a **FastAPI** service (`api/main.py` exposing `GET /health` and `POST /chat` with CORS enabled) for direct website embedding. |
| **Accurate and context-aware product and service responses** | Metadata module filtering, distance thresholds, dynamic product catalog listing, company-specific leave policy handling, cross-module filter guidance (`switch_module`), and sales escalation (`SALES_EMAIL` / `SALES_CONTACT`). |
| **System documentation and knowledge base update mechanism** | Complete `README.md` documentation, a PIN-protected **Admin: Launch / Update Product** uploader in the Streamlit sidebar (`app.py`), and CLI re-indexing via `python -m ingestion.ingest`. |

## Project Architecture

    tenbitflow_ai_agent/
    ├── agent/
    │   └── rag_agent.py          # Intent routing, module filtering, leave policy & sales handoff
    ├── api/
    │   └── main.py               # FastAPI endpoints (/health, /chat) for website integration
    ├── data/
    │   ├── documents/            # Source product documentation (.md / .txt)
    │   └── vector_db/            # Local persistent ChromaDB storage (generated on ingest)
    ├── generation/
    │   └── llm.py                # Grounded answer generation via Ollama
    ├── ingestion/
    │   └── ingest.py             # Heading-aware chunking & ChromaDB indexing
    ├── retrieval/
    │   └── retriever.py          # Embedding search & product metadata filtering
    ├── tests/
    │   └── test_agent_routes.py  # Unit tests for agent routing and handoff behavior
    ├── app.py                    # Streamlit assistant UI & PIN-protected admin updater
    ├── config.py                 # Paths, models, retrieval parameters, sales & admin settings
    ├── requirements.txt          # Python package dependencies
    └── README.md                 # System documentation

## Setup & Execution Guide

### 1. Create Virtual Environment & Install Dependencies

    python -m venv .venv
    (Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& .\.venv\Scripts\Activate.ps1)
    pip install -r requirements.txt

### 2. Configure `config.py` & Start Ollama

- Verify `EMBEDDING_MODEL` (`all-MiniLM-L6-v2`) and `OLLAMA_MODEL` (`qwen2.5:1.5b`).
- Set your final `SALES_EMAIL`, `SALES_CONTACT`, and `ADMIN_PIN`.
- Ensure **Ollama** is running locally and `qwen2.5:1.5b` is pulled (`ollama pull qwen2.5:1.5b`).

### 3. Index the Knowledge Base

    python -m ingestion.ingest

### 4. Launch the Assistant UI (Streamlit)

    streamlit run app.py

### 5. Launch the Website API (FastAPI)

    uvicorn api.main:app --host 127.0.0.1 --port 8000

- Health check: `GET http://127.0.0.1:8000/health`
- Chat endpoint: `POST http://127.0.0.1:8000/chat` with JSON `{"message": "...", "module": "All Modules"}`
- Interactive API docs: `http://127.0.0.1:8000/docs`

### 6. Run Tests

    pytest

## Updating the Knowledge Base (New Product Launch)

1. **Via Streamlit Admin Panel:** Open the sidebar in `app.py`, expand **Admin: Launch / Update Product**, enter `ADMIN_PIN`, upload the new `.md` or `.txt` product file, and click **Save & Sync Bot**. This saves the file to `data/documents/`, re-runs `ingest_documents()`, and refreshes cached resources.
2. **Via CLI:** Add or update `.md` / `.txt` files inside `data/documents/` and run:

    python -m ingestion.ingest