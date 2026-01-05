"""Document ingestion pipeline for building the knowledge graph."""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict

from graphrag.processors.document_loader import DocumentLoader
from graphrag.processors.chunker import SemanticChunker
from graphrag.processors.embedder import EmbeddingGenerator
from graphrag.utils.llm_utils import LLMClient
from graphrag.utils.neo4j_utils import Neo4jConnection
import spacy
from thefuzz import fuzz

logger = logging.getLogger(__name__)


class GraphRAGState(BaseModel):
    """State model for the ingestion pipeline."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: List[Dict[str, Any]] = []
    chunks: List[Dict[str, Any]] = []
    entities: List[Dict[str, Any]] = []
    atomic_facts: List[Dict[str, Any]] = []
    errors: List[str] = []


class GraphRAGPipeline:
    """Main ingestion pipeline for transforming documents into a knowledge graph."""

    def __init__(self, config_path: str = "src/graphrag/pipeline/config.yaml"):
        """Initialize the pipeline with configuration.

        Args:
            config_path: Path to configuration YAML file
        """
        self.config = self._load_config(config_path)

        # Initialize components
        self.document_loader = DocumentLoader()

        chunking_config = self.config.get("chunking", {})
        self.chunker = SemanticChunker(
            chunk_size=chunking_config.get("chunk_size", 1000),
            chunk_overlap=chunking_config.get("chunk_overlap", 200),
            min_chunk_size=chunking_config.get("min_chunk_size", 100),
            max_chunk_size=chunking_config.get("max_chunk_size", 2000),
        )

        embedding_config = self.config.get("embeddings", {})
        self.embedder = EmbeddingGenerator(
            model_name=embedding_config.get("model"),
            dimensions=embedding_config.get("dimensions"),
            batch_size=embedding_config.get("batch_size", 32),
        )

        llm_config = self.config.get("llm", {})
        self.llm = LLMClient(
            model=llm_config.get("model"),
            temperature=llm_config.get("extraction", {}).get("temperature", 0.0),
            max_tokens=llm_config.get("extraction", {}).get("max_tokens", 1500),
        )

        self.neo4j = Neo4jConnection()

        # Load SpaCy model for entity resolution
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("SpaCy model not found, entity resolution may be limited")
            self.nlp = None

        logger.info("GraphRAG Pipeline initialized")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return {}

        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _load_documents(self, state: GraphRAGState, document_paths: List[str]) -> GraphRAGState:
        """Load documents using PyMuPDF4LLM."""
        try:
            logger.info(f"Loading {len(document_paths)} documents")
            documents = self.document_loader.load_documents(document_paths)
            state.documents = documents
            logger.info(f"Loaded {len(documents)} documents")
        except Exception as e:
            logger.error(f"Document loading failed: {e}")
            state.errors.append(f"Document loading: {str(e)}")

        return state

    def _chunk_documents(self, state: GraphRAGState) -> GraphRAGState:
        """Chunk documents using Chonkie for semantic chunking."""
        try:
            logger.info("Chunking documents")
            chunks = self.chunker.chunk_documents(state.documents)
            state.chunks = chunks
            logger.info(f"Created {len(chunks)} chunks")
        except Exception as e:
            logger.error(f"Chunking failed: {e}")
            state.errors.append(f"Chunking: {str(e)}")

        return state

    def _extract_entities(self, state: GraphRAGState) -> GraphRAGState:
        """Extract entities from chunks using LLM."""
        try:
            logger.info("Extracting entities from chunks")
            entity_types = self.config.get("entity_extraction", {}).get(
                "entity_types", ["PERSON", "ORGANIZATION", "LOCATION", "CONCEPT"]
            )

            all_entities = []
            for i, chunk in enumerate(state.chunks):
                try:
                    result = self.llm.extract_entities(chunk["text"], entity_types)
                    entities = result.get("entities", [])

                    # Add chunk metadata to each entity
                    for entity in entities:
                        entity["chunk_id"] = chunk["chunk_id"]
                        entity["source"] = chunk.get("source")

                    all_entities.extend(entities)

                    if (i + 1) % 10 == 0:
                        logger.info(f"Processed {i + 1}/{len(state.chunks)} chunks for entities")

                except Exception as e:
                    logger.warning(f"Entity extraction failed for chunk {i}: {e}")
                    continue

            state.entities = all_entities
            logger.info(f"Extracted {len(all_entities)} entities")

        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            state.errors.append(f"Entity extraction: {str(e)}")

        return state

    def _extract_atomic_facts(self, state: GraphRAGState) -> GraphRAGState:
        """Extract atomic facts from chunks using LLM.

        Atomic facts are the smallest indivisible units of information.
        """
        try:
            logger.info("Extracting atomic facts from chunks")
            max_facts = self.config.get("atomic_facts", {}).get("max_facts_per_chunk", 10)

            all_facts = []
            for i, chunk in enumerate(state.chunks):
                try:
                    result = self.llm.extract_atomic_facts(chunk["text"], max_facts)
                    facts = result.get("atomic_facts", [])

                    # Add chunk metadata to each fact
                    for fact in facts:
                        fact["chunk_id"] = chunk["chunk_id"]
                        fact["source"] = chunk.get("source")

                    all_facts.extend(facts)

                    if (i + 1) % 10 == 0:
                        logger.info(f"Processed {i + 1}/{len(state.chunks)} chunks for facts")

                except Exception as e:
                    logger.warning(f"Fact extraction failed for chunk {i}: {e}")
                    continue

            state.atomic_facts = all_facts
            logger.info(f"Extracted {len(all_facts)} atomic facts")

        except Exception as e:
            logger.error(f"Atomic fact extraction failed: {e}")
            state.errors.append(f"Atomic fact extraction: {str(e)}")

        return state

    def _create_vector_embeddings(self, state: GraphRAGState) -> GraphRAGState:
        """Create vector embeddings for atomic facts."""
        try:
            logger.info("Creating vector embeddings for atomic facts")

            # Extract fact texts
            fact_texts = [fact["atomic_fact"] for fact in state.atomic_facts]

            # Generate embeddings
            embeddings = self.embedder.embed_texts(fact_texts)

            # Add embeddings to facts
            for fact, embedding in zip(state.atomic_facts, embeddings):
                fact["embedding"] = embedding

            logger.info(f"Created {len(embeddings)} embeddings")

        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            state.errors.append(f"Embedding generation: {str(e)}")

        return state

    def _write_to_neo4j(self, state: GraphRAGState) -> GraphRAGState:
        """Write atomic facts and entities to Neo4j."""
        try:
            logger.info("Writing data to Neo4j")

            # Create entity nodes first
            entity_id_map = {}
            for entity in state.entities:
                try:
                    entity_id = self.neo4j.create_entity_node(
                        entity_name=entity["text"],
                        entity_type=entity["type"],
                        metadata={"context": entity.get("context", "")}
                    )
                    entity_id_map[entity["text"]] = entity_id
                except Exception as e:
                    logger.warning(f"Failed to create entity {entity['text']}: {e}")
                    continue

            logger.info(f"Created {len(entity_id_map)} entity nodes")

            # Create fact nodes and link to entities
            fact_count = 0
            for fact in state.atomic_facts:
                try:
                    # Create fact node
                    fact_id = self.neo4j.create_fact_node(
                        fact=fact["atomic_fact"],
                        embedding=fact["embedding"],
                        metadata={
                            "source": fact.get("source"),
                            "chunk_id": fact.get("chunk_id"),
                        }
                    )

                    # Link to entities mentioned in this fact
                    for key_element in fact.get("key_elements", []):
                        if key_element in entity_id_map:
                            self.neo4j.link_fact_to_entity(fact_id, entity_id_map[key_element])

                    fact_count += 1

                except Exception as e:
                    logger.warning(f"Failed to create fact: {e}")
                    continue

            logger.info(f"Created {fact_count} fact nodes")

        except Exception as e:
            logger.error(f"Neo4j write failed: {e}")
            state.errors.append(f"Neo4j write: {str(e)}")

        return state

    def _resolve_entities(self, state: GraphRAGState) -> GraphRAGState:
        """Resolve and deduplicate entities using fuzzy matching."""
        try:
            logger.info("Resolving duplicate entities")

            if not self.config.get("entity_resolution", {}).get("enabled", True):
                logger.info("Entity resolution disabled")
                return state

            threshold = self.config.get("entity_resolution", {}).get("similarity_threshold", 0.95)

            # Get all entities from Neo4j
            query = "MATCH (e:EntityNode) RETURN elementId(e) as id, e.name as name, e.type as type"
            entities = self.neo4j.execute_query(query)

            # Group by type for more accurate matching
            entities_by_type = {}
            for entity in entities:
                entity_type = entity["type"]
                if entity_type not in entities_by_type:
                    entities_by_type[entity_type] = []
                entities_by_type[entity_type].append(entity)

            # Find and merge duplicates within each type
            merge_count = 0
            for entity_type, entity_list in entities_by_type.items():
                for i, entity1 in enumerate(entity_list):
                    for entity2 in entity_list[i + 1:]:
                        # Calculate similarity
                        similarity = fuzz.ratio(entity1["name"], entity2["name"]) / 100.0

                        if similarity >= threshold:
                            logger.info(f"Merging {entity1['name']} and {entity2['name']} (similarity: {similarity:.2f})")

                            # Use shorter name as canonical
                            canonical = entity1["name"] if len(entity1["name"]) <= len(entity2["name"]) else entity2["name"]

                            self.neo4j.merge_entities(entity1["id"], entity2["id"], canonical)
                            merge_count += 1

            logger.info(f"Merged {merge_count} duplicate entities")

        except Exception as e:
            logger.error(f"Entity resolution failed: {e}")
            state.errors.append(f"Entity resolution: {str(e)}")

        return state

    def ingest_documents(self, document_paths: List[str]) -> Dict[str, Any]:
        """Ingest documents into the knowledge graph.

        Args:
            document_paths: List of paths to documents to ingest

        Returns:
            Dictionary with ingestion results and statistics
        """
        logger.info(f"Starting ingestion of {len(document_paths)} documents")

        # Initialize state
        state = GraphRAGState()

        # Execute pipeline stages sequentially
        state = self._load_documents(state, document_paths)
        state = self._chunk_documents(state)
        state = self._extract_entities(state)
        state = self._extract_atomic_facts(state)
        state = self._create_vector_embeddings(state)
        state = self._write_to_neo4j(state)
        state = self._resolve_entities(state)

        # Compile results
        results = {
            "status": "completed" if not state.errors else "completed_with_errors",
            "documents_processed": len(state.documents),
            "chunks_created": len(state.chunks),
            "entities_extracted": len(state.entities),
            "facts_extracted": len(state.atomic_facts),
            "errors": state.errors,
        }

        logger.info(f"Ingestion complete: {results}")
        return results

    def close(self):
        """Close connections."""
        if self.neo4j:
            self.neo4j.close()
