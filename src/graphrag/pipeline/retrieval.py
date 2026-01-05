"""Query retrieval and intelligent routing for GraphRAG."""

import logging
from typing import Optional, Dict, Any, List
import json
import yaml
from pathlib import Path

from graphrag.utils.llm_utils import LLMClient
from graphrag.utils.neo4j_utils import Neo4jConnection
from graphrag.processors.embedder import EmbeddingGenerator

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Fallback retriever using vector + keyword search."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize hybrid retriever.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.neo4j = Neo4jConnection()

        # Initialize embedding model
        embedding_config = config.get("embeddings", {})
        self.embedder = EmbeddingGenerator(
            model_name=embedding_config.get("model"),
            dimensions=embedding_config.get("dimensions"),
        )

        # Initialize LLM for answer synthesis
        llm_config = config.get("llm", {})
        self.llm = LLMClient(
            model=llm_config.get("model"),
            temperature=llm_config.get("reasoning", {}).get("temperature", 0.3),
            max_tokens=llm_config.get("reasoning", {}).get("max_tokens", 3000),
        )

        retrieval_config = config.get("hybrid_retrieval", {})
        self.vector_top_k = retrieval_config.get("vector_search", {}).get("top_k", 5)
        self.vector_min_score = retrieval_config.get("vector_search", {}).get("min_score", 0.5)
        self.keyword_top_k = retrieval_config.get("keyword_search", {}).get("top_k", 5)
        self.rerank = retrieval_config.get("rerank", True)

        logger.info("HybridRetriever initialized")

    def answer_question(self, question: str) -> Dict[str, Any]:
        """Answer question using hybrid vector + keyword search.

        Args:
            question: User's question

        Returns:
            Dictionary with answer and metadata
        """
        try:
            logger.info(f"Processing question: {question}")

            # 1. Embed question
            question_embedding = self.embedder.embed_text(question)

            # 2. Vector search
            vector_results = self._vector_search(question_embedding)
            logger.info(f"Vector search returned {len(vector_results)} results")

            # 3. Keyword search
            keyword_results = self._keyword_search(question)
            logger.info(f"Keyword search returned {len(keyword_results)} results")

            # 4. Merge and rank results
            merged_results = self._merge_results(vector_results, keyword_results)
            logger.info(f"Merged to {len(merged_results)} unique results")

            if not merged_results:
                return {
                    "answer": "I don't have enough information to answer this question.",
                    "sources": [],
                    "facts_used": [],
                    "confidence": 0.0,
                    "route": "hybrid",
                    "path": "hybrid_fast"
                }

            # 5. Generate answer with LLM
            answer = self._generate_answer(question, merged_results)

            # Calculate confidence based on top score
            top_score = merged_results[0].get("score", 0.0) if merged_results else 0.0

            return {
                "answer": answer,
                "sources": [r.get("fact") for r in merged_results[:5]],
                "facts_used": merged_results[:10],  # Include full fact objects with scores
                "confidence": float(top_score),
                "route": "hybrid",
                "path": "hybrid_fast",
                "num_sources": len(merged_results)
            }

        except Exception as e:
            logger.error(f"Hybrid retrieval failed: {e}")
            return {
                "answer": f"Error during retrieval: {str(e)}",
                "sources": [],
                "facts_used": [],
                "confidence": 0.0,
                "route": "hybrid",
                "path": "hybrid_fast_error"
            }

    def _vector_search(self, embedding: List[float]) -> List[Dict[str, Any]]:
        """Perform vector similarity search in Neo4j."""
        try:
            results = self.neo4j.vector_search(
                query_embedding=embedding,
                top_k=self.vector_top_k,
                min_score=self.vector_min_score
            )
            return results
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")
            return []

    def _keyword_search(self, query: str) -> List[Dict[str, Any]]:
        """Perform fulltext keyword search in Neo4j."""
        try:
            results = self.neo4j.keyword_search(
                query_text=query,
                top_k=self.keyword_top_k
            )
            return results
        except Exception as e:
            logger.warning(f"Keyword search failed: {e}")
            return []

    def _merge_results(
        self, vector_results: List[Dict[str, Any]], keyword_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Merge and deduplicate results from both searches."""
        # Create a dict to track unique facts by ID
        merged = {}

        # Weight for combining scores
        vector_weight = self.config.get("hybrid_retrieval", {}).get("vector_weight", 0.7)
        keyword_weight = self.config.get("hybrid_retrieval", {}).get("keyword_weight", 0.3)

        # Add vector results
        for result in vector_results:
            fact_id = result.get("id")
            merged[fact_id] = {
                **result,
                "vector_score": result.get("score", 0.0),
                "keyword_score": 0.0,
            }

        # Add/update with keyword results
        for result in keyword_results:
            fact_id = result.get("id")
            if fact_id in merged:
                merged[fact_id]["keyword_score"] = result.get("score", 0.0)
            else:
                merged[fact_id] = {
                    **result,
                    "vector_score": 0.0,
                    "keyword_score": result.get("score", 0.0),
                }

        # Calculate combined scores
        for fact_id, result in merged.items():
            result["score"] = (
                result["vector_score"] * vector_weight +
                result["keyword_score"] * keyword_weight
            )

        # Sort by combined score
        merged_list = sorted(merged.values(), key=lambda x: x["score"], reverse=True)

        return merged_list

    def _generate_answer(self, question: str, context: List[Dict[str, Any]]) -> str:
        """Generate answer using LLM with retrieved context."""
        # Extract facts for context
        facts_text = "\n".join([f"- {item.get('fact', '')}" for item in context[:10]])

        prompt = f"""Based on the following facts, answer the question directly and confidently.

Question: {question}

Facts:
{facts_text}

Answer:"""

        try:
            answer = self.llm.invoke(prompt)
            return answer
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            return "Unable to generate answer due to an error."

    def close(self):
        """Close connections."""
        if self.neo4j:
            self.neo4j.close()


class RetrievalChain:
    """Intelligent router that classifies queries and routes to optimal retrieval path."""

    def __init__(self, config_path: str = "src/graphrag/pipeline/config.yaml"):
        """Initialize retrieval chain with configuration.

        Args:
            config_path: Path to configuration YAML file
        """
        self.config = self._load_config(config_path)

        # Initialize LLM for routing
        llm_config = self.config.get("llm", {})
        self.llm = LLMClient(
            model=llm_config.get("model"),
            temperature=0.0,  # Deterministic for routing
        )

        # Initialize hybrid retriever
        self.hybrid_retriever = HybridRetriever(self.config)

        # Initialize GraphReader (lazy loading)
        self._graph_reader = None

        self.agentic_enabled = self.config.get("routing", {}).get("enabled", True)

        logger.info("RetrievalChain initialized")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return {}

        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    @property
    def graph_reader(self):
        """Lazy load GraphReader."""
        if self._graph_reader is None:
            from graphrag.pipeline.graph_reader import GraphReaderRetriever
            self._graph_reader = GraphReaderRetriever(self.config)
        return self._graph_reader

    def _classify_question_complexity(self, question: str) -> str:
        """Classify question complexity using LLM.

        Args:
            question: User's question

        Returns:
            "simple" or "complex"
        """
        try:
            complexity = self.llm.classify_complexity(question)
            logger.info(f"Question classified as: {complexity}")
            return complexity
        except Exception as e:
            logger.warning(f"Complexity classification failed: {e}, defaulting to simple")
            return "simple"

    def answer_question(
        self, question: str, use_agentic: Optional[bool] = None
    ) -> Dict[str, Any]:
        """Answer a question using intelligent routing.

        Args:
            question: User's question
            use_agentic: Force agentic (True) or fast path (False), or auto-detect (None)

        Returns:
            Dictionary with answer and metadata
        """
        # 1. Determine Complexity
        if use_agentic is None:
            complexity = self._classify_question_complexity(question)
        else:
            complexity = "complex" if use_agentic else "simple"

        logger.info(f"Question classified as: {complexity}")

        # 2. Try GraphReader (Primary path for complex queries)
        if complexity == "complex" and self.agentic_enabled:
            try:
                logger.info("Using GraphReader agentic path")
                return self.graph_reader.run_retrieval(question, complexity)
            except Exception as e:
                logger.error(f"GraphReader failed: {e}")
                logger.info("Falling back to hybrid retrieval")

        # 3. Fallback: Fast Path (hybrid retrieval)
        logger.info("Using fast path (hybrid retrieval)")
        return self.hybrid_retriever.answer_question(question)

    def close(self):
        """Close connections."""
        if self.hybrid_retriever:
            self.hybrid_retriever.close()
        if self._graph_reader:
            self._graph_reader.close()
