from pathlib import Path
import re
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
    VECTOR_DB_DIR,
)

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def _extract_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"## Page {idx}\n{extracted}")
    return "\n\n".join(pages).strip()


def load_documents(docs_dir: Path) -> list[dict]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")

    docs = []
    for file_path in sorted(docs_dir.iterdir()):
        ext = file_path.suffix.lower()
        if not file_path.is_file() or ext not in SUPPORTED_EXTENSIONS:
            continue

        if ext == ".pdf":
            try:
                content = _extract_pdf_text(file_path)
            except Exception as exc:
                print(f"Warning: Could not read PDF '{file_path.name}': {exc}")
                continue
            if not content:
                print(f"Warning: No extractable text found in PDF '{file_path.name}' (may be scanned).")
                continue
        else:
            content = file_path.read_text(encoding="utf-8", errors="replace").strip()

        if content:
            docs.append({
                "source": file_path.name,
                "product_name": file_path.stem.replace("_", " ").title(),
                "content": content,
            })
    return docs


def _split_oversized_block(block: str, chunk_size: int, overlap: int) -> list[str]:
    if len(block) <= chunk_size:
        return [block.strip()] if block.strip() else []

    parts = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(block):
        end = min(len(block), start + chunk_size)
        piece = block[start:end].strip()
        if piece:
            parts.append(piece)
        if end == len(block):
            break
        start += step
    return parts


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if not text:
        return []

    sections: list[tuple[str, str]] = []
    current_headings: dict[int, str] = {}
    current_lines: list[str] = []

    def flush_section() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        header_path = " > ".join(
            current_headings[lvl] for lvl in sorted(current_headings) if current_headings[lvl]
        )
        sections.append((header_path, body))

    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            flush_section()
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            current_headings[level] = title
            for deeper in [k for k in current_headings if k > level]:
                del current_headings[deeper]
            current_lines.append(line.strip())
        else:
            current_lines.append(line)

    flush_section()

    chunks: list[str] = []
    for header_path, body in sections:
        prefix = f"[{header_path}]\n" if header_path and not body.startswith("#") else ""
        available_size = max(200, chunk_size - len(prefix))
        for piece in _split_oversized_block(body, available_size, overlap):
            full_chunk = f"{prefix}{piece}".strip() if not piece.startswith("[") else piece
            chunks.append(full_chunk)

    return chunks


def ingest_documents() -> int:
    docs = load_documents(DOCUMENTS_DIR)

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(name=COLLECTION_NAME)

    if not docs:
        return 0

    embedder = SentenceTransformer(EMBEDDING_MODEL)

    ids = []
    documents = []
    metadatas = []

    for doc in docs:
        parts = chunk_text(doc["content"])
        for idx, part in enumerate(parts):
            ids.append(f"{doc['source']}_chunk_{idx}")
            documents.append(part)
            metadatas.append({
                "source": doc["source"],
                "product": doc["product_name"],
                "chunk_index": idx,
            })

    embeddings = embedder.encode(documents, show_progress_bar=False).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(documents)


if __name__ == "__main__":
    total_chunks = ingest_documents()
    print(f"Ingestion complete! Stored {total_chunks} chunks in '{COLLECTION_NAME}'.")