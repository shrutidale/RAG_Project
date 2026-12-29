import re
from uuid import uuid4
from pymilvus import DataType, MilvusClient

from app.core.config import (
    COLLECTION_NAME,
    MILVUS_DB_NAME,
    MILVUS_TOKEN,
    MILVUS_URI,
    TOP_K,
)
from app.services.embedding import embedding_service


class VectorStore:
    def __init__(self) -> None:
        client_options = {"uri": MILVUS_URI, "db_name": MILVUS_DB_NAME}
        if MILVUS_TOKEN:
            client_options["token"] = MILVUS_TOKEN
        self.client = MilvusClient(**client_options)

        embedding_dimension = len(
            embedding_service.generate_embeddings(["Milvus embedding dimension check"])[0]
        )

        if not self.client.has_collection(collection_name=COLLECTION_NAME):
            schema = MilvusClient.create_schema(
                auto_id=False,
                enable_dynamic_field=False,
            )
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=36,
            )
            schema.add_field(
                field_name="embedding",
                datatype=DataType.FLOAT_VECTOR,
                dim=embedding_dimension,
            )
            schema.add_field(
                field_name="document",
                datatype=DataType.VARCHAR,
                max_length=65535,
            )
            schema.add_field(
                field_name="source",
                datatype=DataType.VARCHAR,
                max_length=2048,
            )
            schema.add_field(field_name="chunk_index", datatype=DataType.INT64)

            index_params = MilvusClient.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                schema=schema,
                index_params=index_params,
            )
        self.client.load_collection(collection_name=COLLECTION_NAME)

        self._lexical_count = -1
        self._lexical_documents: list[str] = []
        self._lexical_metadatas: list[dict[str, str | int]] = []

    def _refresh_lexical_corpus(self) -> None:
        stats = self.client.get_collection_stats(collection_name=COLLECTION_NAME)
        count = int(stats["row_count"])
        if count == self._lexical_count:
            return

        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        iterator = self.client.query_iterator(
            collection_name=COLLECTION_NAME,
            batch_size=1000,
            filter="",
            output_fields=["document", "source", "chunk_index"],
            consistency_level="Strong",
        )
        try:
            while rows := iterator.next():
                for row in rows:
                    documents.append(row["document"])
                    metadatas.append({
                        "source": row["source"],
                        "chunk_index": row["chunk_index"],
                    })
        finally:
            iterator.close()

        self._lexical_documents = documents
        self._lexical_metadatas = metadatas
        self._lexical_count = count

    @staticmethod
    def _query_terms(question: str) -> list[str]:
        return list(dict.fromkeys(re.findall(r"[a-z0-9]+", question.lower())))

    def add_documents(self, chunks: list[str], source: str) -> int:
        if not chunks:
            return 0

        embeddings = embedding_service.generate_embeddings(chunks)
        ids = [str(uuid4()) for _ in chunks]
        self.client.insert(
            collection_name=COLLECTION_NAME,
            data=[
                {
                    "id": document_id,
                    "embedding": embedding,
                    "document": chunk,
                    "source": source,
                    "chunk_index": index,
                }
                for index, (document_id, chunk, embedding) in enumerate(
                    zip(ids, chunks, embeddings)
                )
            ],
        )
        self._lexical_count = -1
        return len(chunks)

    def search(self, question: str, top_k: int = TOP_K) -> list[dict]:
        self._refresh_lexical_corpus()
        if not self._lexical_documents:
            return []

        query_embedding = embedding_service.generate_embeddings([question])
        dense_limit = max(top_k * 4, top_k)
        result = self.client.search(
            collection_name=COLLECTION_NAME,
            data=query_embedding,
            anns_field="embedding",
            limit=dense_limit,
            search_params={"metric_type": "COSINE", "params": {}},
            output_fields=["document", "source", "chunk_index"],
            consistency_level="Strong",
        )

        hits = result[0] if result else []
        terms = self._query_terms(question)

        candidates: dict[tuple[str, str], dict] = {}
        dense_ranks: dict[tuple[str, str], int] = {}
        for rank, hit in enumerate(hits, start=1):
            entity = hit["entity"]
            doc = entity["document"]
            source = entity.get("source", "unknown")
            key = (source, doc)
            dense_ranks[key] = rank
            if key not in candidates:
                candidates[key] = {
                    "content": doc,
                    "source": source,
                    "chunk_index": entity.get("chunk_index"),
                    "distance": 1.0 - hit["distance"],
                }

        lexical_ranks: dict[tuple[str, str], int] = {}
        lexical_scores: list[tuple[int, tuple[str, str]]] = []
        for doc, metadata in zip(self._lexical_documents, self._lexical_metadatas):
            normalized_doc = doc.lower()
            term_matches = sum(normalized_doc.count(term) for term in terms)
            if term_matches:
                source = str(metadata.get("source", "unknown"))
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
