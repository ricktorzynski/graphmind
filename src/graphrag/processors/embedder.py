"""Vector embedding generation using sentence-transformers."""

import logging
from typing import List, Union
from sentence_transformers import SentenceTransformer
import os

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate vector embeddings for text."""

    def __init__(
        self,
        model_name: str = None,
        dimensions: int = None,
        batch_size: int = 32,
    ):
        """Initialize embedding generator.

        Args:
            model_name: Name of sentence-transformers model
            dimensions: Expected embedding dimensions (for validation)
            batch_size: Batch size for embedding generation
        """
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.expected_dimensions = dimensions or int(os.getenv("EMBEDDING_DIMENSIONS", "384"))
        self.batch_size = batch_size

        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)

        # Verify dimensions
        test_embedding = self.model.encode(["test"], show_progress_bar=False)[0]
        actual_dimensions = len(test_embedding)

        if actual_dimensions != self.expected_dimensions:
            logger.warning(
                f"Model produces {actual_dimensions}-dim embeddings, "
                f"expected {self.expected_dimensions}. Updating expected dimensions."
            )
            self.expected_dimensions = actual_dimensions

        logger.info(f"Embedding model loaded (dimensions={self.expected_dimensions})")

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text.

        Args:
            text: Input text

        Returns:
            List of float values representing the embedding
        """
        embedding = self.model.encode([text], show_progress_bar=False)[0]
        return embedding.tolist()

    def embed_texts(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of input texts
            show_progress: Whether to show progress bar

        Returns:
            List of embeddings
        """
        if not texts:
            return []

        logger.info(f"Generating embeddings for {len(texts)} texts")

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
        )

        # Convert to list of lists
        embeddings_list = [emb.tolist() for emb in embeddings]

        logger.info(f"Generated {len(embeddings_list)} embeddings")
        return embeddings_list

    def embed_chunks(self, chunks: List[dict]) -> List[dict]:
        """Add embeddings to chunk dictionaries.

        Args:
            chunks: List of chunk dictionaries with 'text' key

        Returns:
            Updated chunk dictionaries with 'embedding' key
        """
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embed_texts(texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding

        return chunks

    @property
    def dimensions(self) -> int:
        """Get embedding dimensions."""
        return self.expected_dimensions
