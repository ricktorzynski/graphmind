"""Document loading using PyMuPDF4LLM."""

import logging
from pathlib import Path
from typing import List, Dict, Any
import pymupdf4llm

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Load and parse documents using PyMuPDF4LLM."""

    def __init__(self):
        """Initialize document loader."""
        pass

    def load_pdf(self, file_path: str) -> Dict[str, Any]:
        """Load a PDF document and extract text with layout preservation.

        Args:
            file_path: Path to PDF file

        Returns:
            Dictionary with document text and metadata
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"PDF file not found: {file_path}")

            logger.info(f"Loading PDF: {file_path}")

            # Use PyMuPDF4LLM to extract markdown text with layout preservation
            md_text = pymupdf4llm.to_markdown(str(file_path))

            logger.info(f"Loaded PDF with {len(md_text)} characters")

            return {
                "text": md_text,
                "source": str(file_path),
                "filename": file_path.name,
                "type": "pdf",
            }

        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {e}")
            raise

    def load_text(self, file_path: str) -> Dict[str, Any]:
        """Load a plain text file.

        Args:
            file_path: Path to text file

        Returns:
            Dictionary with document text and metadata
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"Text file not found: {file_path}")

            logger.info(f"Loading text file: {file_path}")

            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()

            logger.info(f"Loaded text file with {len(text)} characters")

            return {
                "text": text,
                "source": str(file_path),
                "filename": file_path.name,
                "type": "text",
            }

        except Exception as e:
            logger.error(f"Failed to load text file {file_path}: {e}")
            raise

    def load_document(self, file_path: str) -> Dict[str, Any]:
        """Load a document (auto-detect type).

        Args:
            file_path: Path to document file

        Returns:
            Dictionary with document text and metadata
        """
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        if suffix == '.pdf':
            return self.load_pdf(str(file_path))
        elif suffix in ['.txt', '.md']:
            return self.load_text(str(file_path))
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

    def load_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Load multiple documents.

        Args:
            file_paths: List of paths to document files

        Returns:
            List of document dictionaries
        """
        documents = []
        for file_path in file_paths:
            try:
                doc = self.load_document(file_path)
                documents.append(doc)
            except Exception as e:
                logger.error(f"Skipping {file_path} due to error: {e}")
                continue

        logger.info(f"Loaded {len(documents)}/{len(file_paths)} documents")
        return documents
