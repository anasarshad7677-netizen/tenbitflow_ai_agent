from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
VECTOR_DB_DIR = BASE_DIR / "data" / "vector_db"

COLLECTION_NAME = "tenbitflow_products"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen2.5:1.5b"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
TOP_K = 3

# Customer handoff contact for pricing, final reviews, or unsupported queries
SALES_EMAIL = "sales@tenbitflow.com"
SALES_CONTACT = "+92-000-111-222"

# Admin PIN for adding/updating product docs from the UI
ADMIN_PIN = "tenbit2026"

import os

# External API fallback for out-of-KB / general queries (OpenAI-compatible endpoint)
EXTERNAL_API_ENABLED = os.getenv("EXTERNAL_API_ENABLED", "true").lower() == "true"
EXTERNAL_API_URL = os.getenv("EXTERNAL_API_URL", "https://api.openai.com/v1/chat/completions")
EXTERNAL_API_KEY = os.getenv("EXTERNAL_API_KEY", "")
EXTERNAL_API_MODEL = os.getenv("EXTERNAL_API_MODEL", "gpt-4o-mini")