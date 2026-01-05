"""Semantic chunking using Chonkie."""

import logging
from typing import List, Dict, Any
from chonkie import SemanticChunker as ChonkieSemanticChunker

logger = logging.getLogger(__name__)


class SemanticChunker:
    """Semantic document chunking using Chonkie."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000,
    ):
        """Initialize semantic chunker.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size
            max_chunk_size: Maximum chunk size
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

        # Initialize Chonkie semantic chunker
        self.chunker = ChonkieSemanticChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        logger.info(
            f"Initialized SemanticChunker (size={chunk_size}, overlap={chunk_overlap})"
        )

    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Chunk text into semantic blocks.

        Args:
            text: Input text to chunk
            metadata: Metadata to attach to each chunk (source, filename, etc.)

        Returns:
            List of chunk dictionaries with text and metadata
        """
        metadata = metadata or {}

        try:
            # Use Chonkie to perform semantic chunking
            chunks = self.chunker.chunk(text)

            # Convert to our format
            chunk_dicts = []
            for i, chunk in enumerate(chunks):
                chunk_text = chunk.text if hasattr(chunk, 'text') else str(chunk)

                # Filter by size constraints
                if len(chunk_text) < self.min_chunk_size:
                    logger.debug(f"Skipping chunk {i}: too small ({len(chunk_text)} chars)")
                    continue

                if len(chunk_text) > self.max_chunk_size:
                    logger.warning(f"Chunk {i} exceeds max size, truncating")
                    chunk_text = chunk_text[:self.max_chunk_size]

                chunk_dict = {
                    "text": chunk_text,
                    "chunk_id": f"{metadata.get('source', 'unknown')}_{i}",
                    "chunk_index": i,
                    "char_count": len(chunk_text),
                    **metadata,  # Include source, filename, etc.
                }

                chunk_dicts.append(chunk_dict)

            logger.info(f"Created {len(chunk_dicts)} semantic chunks from {len(text)} characters")
            return chunk_dicts

        except Exception as e:
            logger.error(f"Chunking failed: {e}")
            raise

    def chunk_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Chunk a document dictionary.

        Args:
            document: Document dictionary from DocumentLoader

        Returns:
            List of chunk dictionaries
        """
        text = document.get("text", "")
        metadata = {
            "source": document.get("source"),
            "filename": document.get("filename"),
            "type": document.get("type"),
        }

        return self.chunk_text(text, metadata)

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunk multiple documents.

        Args:
            documents: List of document dictionaries

        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)

        logger.info(f"Total chunks created: {len(all_chunks)} from {len(documents)} documents")
        return all_chunks
