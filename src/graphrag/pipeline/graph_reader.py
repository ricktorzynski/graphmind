"""Agentic GraphReader for multi-hop reasoning and graph traversal."""

import logging
from typing import Dict, Any, List, Optional
import json
from pydantic import BaseModel, ConfigDict

from graphrag.utils.llm_utils import LLMClient
from graphrag.utils.neo4j_utils import Neo4jConnection
from graphrag.processors.embedder import EmbeddingGenerator

logger = logging.getLogger(__name__)


class RetrievalState(BaseModel):
    """State model for GraphReader retrieval."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    original_question: str
    notebook: List[Dict[str, Any]] = []  # Accumulated facts
    visited_fact_ids: List[str] = []  # Prevent revisiting
    hop_count: int = 0
    max_hops: int = 5
    evaluation_result: str = "pending"  # pending, sufficient, hop_more
    final_answer: str = ""
    confidence_scores: List[float] = []


class GraphReaderRetriever:
    """Agentic core implementing the thinking loop for multi-hop reasoning.

    The GraphReader implements a state machine with phases for:
    - Discovery: Initial vector search to find entry points
    - Traversal: hop_analyzer performs graph traversal
    - Evaluation: Decides if sufficient information is gathered
    - Synthesis: Compiles facts into coherent answer
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize GraphReader retriever.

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

        # Initialize LLM
        llm_config = config.get("llm", {})
        self.llm = LLMClient(
            model=llm_config.get("model"),
            temperature=llm_config.get("reasoning", {}).get("temperature", 0.3),
            max_tokens=llm_config.get("reasoning", {}).get("max_tokens", 3000),
        )

        # GraphReader specific config
        gr_config = config.get("graph_reader", {})
        self.max_hops = gr_config.get("max_hops", 5)
        self.initial_top_k = gr_config.get("initial_discovery", {}).get("top_k", 5)
        self.initial_min_score = gr_config.get("initial_discovery", {}).get("min_score", 0.7)
        self.max_neighbors = gr_config.get("hop_traversal", {}).get("max_neighbors", 10)
        self.min_facts_for_eval = gr_config.get("evaluation", {}).get("min_facts", 3)

        logger.info("GraphReaderRetriever initialized")

    def initial_discovery(self, state: RetrievalState) -> RetrievalState:
        """Initial discovery using vector search.

        Performs vector search on Neo4j to find entry point facts.
        Analyzes similarity scores to determine confidence.
        """
        question = state.original_question

        try:
            # Embed question
            question_embedding = self.embedder.embed_text(question)

            # Perform vector search
            results = self.neo4j.vector_search(
                query_embedding=question_embedding,
                top_k=self.initial_top_k,
                min_score=self.initial_min_score
            )

            logger.info(f"Initial discovery found {len(results)} facts")

            # Extract scores to gauge relevance
            scores = [item.get("score", 0.0) for item in results]
            if scores and max(scores) < 0.7:
                logger.warning(f"Low confidence match. Max score: {max(scores):.2f}")

            # Add discovered facts to notebook
            for result in results:
                state.notebook.append({
                    "fact": result.get("fact"),
                    "id": result.get("id"),
                    "score": result.get("score", 0.0),
                    "hop": 0
                })
                state.visited_fact_ids.append(result.get("id"))
                state.confidence_scores.append(result.get("score", 0.0))

            logger.info(f"Added {len(results)} initial facts to notebook")

        except Exception as e:
            logger.error(f"Initial discovery failed: {e}")

        return state

    def hop_analyzer(self, state: RetrievalState) -> RetrievalState:
        """Agentic traversal: Performs undirected hop to find related facts.

        Uses Cypher query to traverse graph and find neighboring facts.
        """
        if state.hop_count >= state.max_hops:
            logger.info(f"Max hops ({state.max_hops}) reached")
            return state

        try:
            # Get current fact IDs
            current_fact_ids = [fact["id"] for fact in state.notebook if fact.get("id")]

            if not current_fact_ids:
                logger.warning("No facts to traverse from")
                return state

            # Find neighboring facts via entity relationships
            neighbors = self.neo4j.get_neighboring_facts(
                fact_ids=current_fact_ids,
                visited_facts=state.visited_fact_ids,
                limit=self.max_neighbors
            )

            logger.info(f"Hop {state.hop_count + 1}: Found {len(neighbors)} neighbors")

            # Add new facts to notebook
            for neighbor in neighbors:
                state.notebook.append({
                    "fact": neighbor.get("fact"),
                    "id": neighbor.get("id"),
                    "hop": state.hop_count + 1
                })
                state.visited_fact_ids.append(neighbor.get("id"))

            state.hop_count += 1

        except Exception as e:
            logger.error(f"Hop analyzer failed: {e}")

        return state

    def evaluate_answer(self, state: RetrievalState) -> RetrievalState:
        """Decides if answer is sufficient, or needs more hops.

        The agent evaluates accumulated facts and decides next action.
        """
        # Skip evaluation if we don't have minimum facts yet
        if len(state.notebook) < self.min_facts_for_eval and state.hop_count < state.max_hops:
            state.evaluation_result = "hop_more"
            logger.info(f"Insufficient facts ({len(state.notebook)}), continuing traversal")
            return state

        try:
            evaluation = self.llm.evaluate_retrieval(
                question=state.original_question,
                facts=state.notebook,
                hop_count=state.hop_count,
                max_hops=state.max_hops
            )

            state.evaluation_result = evaluation
            logger.info(f"Evaluation result: {evaluation}")

        except Exception as e:
            logger.error(f"Evaluation failed: {e}, marking as sufficient")
            state.evaluation_result = "sufficient"

        return state

    def compile_final_answer(self, state: RetrievalState) -> RetrievalState:
        """Synthesize accumulated facts into coherent answer."""
        try:
            logger.info(f"Compiling final answer from {len(state.notebook)} facts")

            answer = self.llm.synthesize_answer(
                question=state.original_question,
                facts=state.notebook
            )

            state.final_answer = answer

        except Exception as e:
            logger.error(f"Answer compilation failed: {e}")
            state.final_answer = "Unable to compile answer due to an error."

        return state

    def run_retrieval(self, question: str, complexity: str = "complex") -> Dict[str, Any]:
        """Run the full retrieval workflow.

        Args:
            question: User's question
            complexity: Query complexity (simple/complex)

        Returns:
            Dictionary with answer and metadata
        """
        logger.info(f"Starting GraphReader retrieval for: {question}")

        # Initialize state
        state = RetrievalState(
            original_question=question,
            max_hops=self.max_hops
        )

        # Execute workflow
        # 1. Initial discovery
        state = self.initial_discovery(state)

        # 2. Iterative hop and evaluate loop
        while state.evaluation_result != "sufficient" and state.hop_count < state.max_hops:
            # Evaluate current state
            state = self.evaluate_answer(state)

            # If we need more hops, continue traversal
            if state.evaluation_result == "hop_more":
                state = self.hop_analyzer(state)
            else:
                break

        # 3. Compile final answer
        state = self.compile_final_answer(state)

        # Calculate average confidence
        avg_confidence = (
            sum(state.confidence_scores) / len(state.confidence_scores)
            if state.confidence_scores else 0.0
        )

        result = {
            "answer": state.final_answer,
            "route": "agentic",
            "path": "agentic",
            "complexity": complexity,
            "hops": state.hop_count,
            "hop_count": state.hop_count,
            "facts_gathered": len(state.notebook),
            "facts_used": state.notebook[:10],  # Include full fact objects
            "notebook": [f.get("fact") for f in state.notebook[:10]],  # Top 10 facts
            "confidence": float(avg_confidence),
            "num_sources": len(state.notebook)
        }

        logger.info(f"GraphReader complete: {state.hop_count} hops, {len(state.notebook)} facts")
        return result

    def close(self):
        """Close connections."""
        if self.neo4j:
            self.neo4j.close()
