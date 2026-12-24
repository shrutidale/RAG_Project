from sentence_transformers import SentenceTransformer
from app.core.config import EMBEDDING_MODEL

class EmbeddingService:
    def __init__(self) -> None:
        # The model is downloaded the first time this service starts.
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

embedding_service = EmbeddingService()
