import re
from uuid import uuid4
import chromadb

from app.core.config import CHROMA_DIR, COLLECTION_NAME, TOP_K
from app.services.embedding import embedding_service

class VectorStore:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._lexical_count = -1
        self._lexical_documents: list[str] = []
        self._lexical_metadatas: list[dict] = []

    def _refresh_lexical_corpus(self) -> None:
        count = self.collection.count()
        if count == self._lexical_count:
            return

        stored = self.collection.get(include=["documents", "metadatas"])
        self._lexical_documents = stored.get("documents") or []
        self._lexical_metadatas = stored.get("metadatas") or []
        self._lexical_count = count

    @staticmethod
    def _query_terms(question: str) -> list[str]:
        return list(dict.fromkeys(re.findall(r"[a-z0-9]+", question.lower())))

    def add_documents(self, chunks: list[str], source: str) -> int:
        if not chunks:
            return 0

        embeddings = embedding_service.generate_embeddings(chunks)
        ids = [str(uuid4()) for _ in chunks]
        metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(self, question: str, top_k: int = TOP_K) -> list[dict]:
        if self.collection.count() == 0:
            return []

        self._refresh_lexical_corpus()
        query_embedding = embedding_service.generate_embeddings([question])
        dense_limit = min(max(top_k * 4, top_k), self.collection.count())
        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=dense_limit,
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        distances = result.get("distances", [[]])[0] or []
        terms = self._query_terms(question)

        candidates: dict[tuple[str, str], dict] = {}
        dense_ranks: dict[tuple[str, str], int] = {}
        for rank, (doc, metadata, distance) in enumerate(
            zip(documents, metadatas, distances), start=1
        ):
            source = metadata.get("source", "unknown")
            key = (source, doc)
            dense_ranks[key] = rank
            if key not in candidates:
                candidates[key] = {
                    "content": doc,
                    "source": source,
                    "chunk_index": metadata.get("chunk_index"),
                    "distance": distance,
                }

        lexical_ranks: dict[tuple[str, str], int] = {}
        lexical_scores: list[tuple[int, tuple[str, str]]] = []
        for index, (doc, metadata) in enumerate(
            zip(self._lexical_documents, self._lexical_metadatas)
        ):
            normalized_doc = doc.lower()
            term_matches = sum(normalized_doc.count(term) for term in terms)
            if term_matches:
                source = metadata.get("source", "unknown")
                key = (source, doc)
                lexical_scores.append((term_matches, key))
                if key not in candidates:
                    candidates[key] = {
                        "content": doc,
                        "source": source,
                        "chunk_index": metadata.get("chunk_index"),
                        "distance": 1.0,
                    }

        lexical_scores.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
        for rank, (_, key) in enumerate(lexical_scores, start=1):
            lexical_ranks[key] = rank

        def hybrid_score(key: tuple[str, str]) -> float:
            dense_rank = dense_ranks.get(key)
            lexical_rank = lexical_ranks.get(key)
            score = 0.0
            if dense_rank:
                score += 1.0 / (60.0 + dense_rank)
            if lexical_rank:
                score += 2.0 / (60.0 + lexical_rank)
            return score

        ranked_keys = sorted(candidates, key=hybrid_score, reverse=True)
        results = []
        seen_documents: set[tuple[str, str]] = set()
        for key in ranked_keys:
            if key in seen_documents:
                continue
            seen_documents.add(key)
            results.append(candidates[key])
            if len(results) == top_k:
                break

        return results

vector_store = VectorStore()
