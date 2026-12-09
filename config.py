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