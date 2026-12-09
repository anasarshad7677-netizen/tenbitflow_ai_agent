import chromadb
from sentence_transformers import SentenceTransformer

from config import COLLECTION_NAME, EMBEDDING_MODEL, TOP_K, VECTOR_DB_DIR


class ProductRetriever:
    def __init__(self, top_k: int = TOP_K):
        self.top_k = top_k
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
        self.collection = self.client.get_collection(name=COLLECTION_NAME)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        product: str | None = None,
    ) -> list[dict]:
        query = query.strip()
        if not query:
            return []

        k = top_k if top_k is not None else self.top_k
        query_embedding = self.embedder.encode([query], show_progress_bar=False).tolist()

        query_kwargs = {
            "query_embeddings": query_embedding,
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if product and product != "All Modules":
            query_kwargs["where"] = {"product": product}

        results = self.collection.query(**query_kwargs)

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        retrieved_items = []
        for doc, meta, dist in zip(docs, metas, dists):
            retrieved_items.append({
                "content": doc,
                "source": meta.get("source", "unknown"),
                "product": meta.get("product", "Unknown Product"),
                "chunk_index": meta.get("chunk_index", -1),
                "distance": round(float(dist), 4),
            })
        return retrieved_items