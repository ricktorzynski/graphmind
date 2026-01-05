"""Neo4j connection and query utilities."""

import os
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase, Driver, Session
import logging

logger = logging.getLogger(__name__)


class Neo4jConnection:
    """Manages Neo4j database connections and operations."""

    def __init__(
        self,
        uri: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ):
        """Initialize Neo4j connection.

        Args:
            uri: Neo4j connection URI (default: from env NEO4J_URI)
            username: Neo4j username (default: from env NEO4J_USERNAME)
            password: Neo4j password (default: from env NEO4J_PASSWORD)
            database: Neo4j database name (default: from env NEO4J_DATABASE)
        """
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.username = username or os.getenv("NEO4J_USERNAME", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")

        if not self.password:
            raise ValueError("Neo4j password must be provided or set in NEO4J_PASSWORD env var")

        self.driver: Optional[Driver] = None
        self._connect()

    def _connect(self):
        """Establish connection to Neo4j."""
        try:
            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.username, self.password)
            )
            self.driver.verify_connectivity()
            logger.info(f"Connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def close(self):
        """Close the Neo4j connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")

    def execute_query(
        self, query: str, parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Execute a Cypher query and return results.

        Args:
            query: Cypher query string
            parameters: Query parameters

        Returns:
            List of result records as dictionaries
        """
        if not self.driver:
            raise RuntimeError("Neo4j driver not initialized")

        with self.driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def execute_write(
        self, query: str, parameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Execute a write transaction.

        Args:
            query: Cypher query string
            parameters: Query parameters

        Returns:
            Summary of the write operation
        """
        if not self.driver:
            raise RuntimeError("Neo4j driver not initialized")

        with self.driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            summary = result.consume()
            return {
                "nodes_created": summary.counters.nodes_created,
                "relationships_created": summary.counters.relationships_created,
                "properties_set": summary.counters.properties_set,
            }

    def create_fact_node(
        self, fact: str, embedding: List[float], metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Create a FactNode in the graph.

        Args:
            fact: The atomic fact text
            embedding: Vector embedding of the fact
            metadata: Additional metadata (source, chunk_id, etc.)

        Returns:
            ID of the created fact node
        """
        metadata = metadata or {}
        query = """
        CREATE (f:FactNode {
            fact: $fact,
            embedding: $embedding,
            source: $source,
            chunk_id: $chunk_id,
            created_at: datetime()
        })
        RETURN elementId(f) as id
        """
        params = {
            "fact": fact,
            "embedding": embedding,
            "source": metadata.get("source", "unknown"),
            "chunk_id": metadata.get("chunk_id", ""),
        }

        result = self.execute_query(query, params)
        return result[0]["id"] if result else None

    def create_entity_node(
        self, entity_name: str, entity_type: str, metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Create or merge an EntityNode in the graph.

        Args:
            entity_name: Name of the entity
            entity_type: Type of entity (PERSON, ORGANIZATION, etc.)
            metadata: Additional metadata

        Returns:
            ID of the created/merged entity node
        """
        metadata = metadata or {}
        query = """
        MERGE (e:EntityNode {name: $name, type: $type})
        ON CREATE SET
            e.created_at = datetime(),
            e.aliases = $aliases
        ON MATCH SET
            e.aliases = CASE
                WHEN size($aliases) > 0 THEN
                    [x IN e.aliases + $aliases WHERE x IS NOT NULL] + e.aliases
                ELSE e.aliases
            END
        RETURN elementId(e) as id
        """
        params = {
            "name": entity_name,
            "type": entity_type,
            "aliases": metadata.get("aliases", []),
        }

        result = self.execute_query(query, params)
        return result[0]["id"] if result else None

    def link_fact_to_entity(self, fact_id: str, entity_id: str):
        """Create HAS_ENTITY relationship between fact and entity.

        Args:
            fact_id: ID of the fact node
            entity_id: ID of the entity node
        """
        query = """
        MATCH (f:FactNode), (e:EntityNode)
        WHERE elementId(f) = $fact_id AND elementId(e) = $entity_id
        MERGE (f)-[:HAS_ENTITY]->(e)
        """
        self.execute_write(query, {"fact_id": fact_id, "entity_id": entity_id})

    def vector_search(
        self, query_embedding: List[float], top_k: int = 5, min_score: float = 0.0
    ) -> List[Dict[str, Any]]:
        """Perform vector similarity search on FactNodes.

        Args:
            query_embedding: Query vector embedding
            top_k: Number of results to return
            min_score: Minimum similarity score threshold

        Returns:
            List of matching facts with scores
        """
        query = """
        CALL db.index.vector.queryNodes('fact_embeddings', $top_k, $embedding)
        YIELD node, score
        WHERE score >= $min_score
        RETURN node.fact as fact, score, elementId(node) as id
        ORDER BY score DESC
        """
        params = {
            "embedding": query_embedding,
            "top_k": top_k,
            "min_score": min_score,
        }

        return self.execute_query(query, params)

    def keyword_search(
        self, query_text: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Perform fulltext keyword search on FactNodes.

        Args:
            query_text: Search query text
            top_k: Number of results to return

        Returns:
            List of matching facts with scores
        """
        query = """
        CALL db.index.fulltext.queryNodes('fact_keywords', $query)
        YIELD node, score
        RETURN node.fact as fact, score, elementId(node) as id
        ORDER BY score DESC
        LIMIT $top_k
        """
        params = {"query": query_text, "top_k": top_k}

        return self.execute_query(query, params)

    def get_neighboring_facts(
        self, fact_ids: List[str], visited_facts: Optional[List[str]] = None, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Get neighboring facts via entity relationships (for graph traversal).

        Args:
            fact_ids: List of current fact IDs
            visited_facts: List of already visited fact IDs to exclude
            limit: Maximum number of neighbors to return

        Returns:
            List of neighboring facts
        """
        visited_facts = visited_facts or []

        query = """
        MATCH (f:FactNode)-[:HAS_ENTITY]->(e:EntityNode)<-[:HAS_ENTITY]-(neighbor:FactNode)
        WHERE elementId(f) IN $fact_ids
          AND NOT elementId(neighbor) IN $fact_ids
          AND NOT elementId(neighbor) IN $visited_facts
        RETURN DISTINCT neighbor.fact as fact, elementId(neighbor) as id
        LIMIT $limit
        """
        params = {
            "fact_ids": fact_ids,
            "visited_facts": visited_facts,
            "limit": limit,
        }

        return self.execute_query(query, params)

    def merge_entities(self, entity_id1: str, entity_id2: str, canonical_name: str):
        """Merge two duplicate entities into one.

        Args:
            entity_id1: ID of first entity
            entity_id2: ID of second entity to merge into first
            canonical_name: The canonical name to use
        """
        query = """
        MATCH (e1:EntityNode), (e2:EntityNode)
        WHERE elementId(e1) = $entity_id1 AND elementId(e2) = $entity_id2

        // Transfer all relationships from e2 to e1
        WITH e1, e2
        MATCH (e2)<-[r:HAS_ENTITY]-(f:FactNode)
        MERGE (f)-[:HAS_ENTITY]->(e1)
        DELETE r

        // Merge aliases
        WITH e1, e2
        SET e1.aliases = CASE
            WHEN e1.aliases IS NULL AND e2.aliases IS NULL THEN []
            WHEN e1.aliases IS NULL THEN e2.aliases
            WHEN e2.aliases IS NULL THEN e1.aliases
            ELSE [x IN e1.aliases + e2.aliases WHERE x IS NOT NULL]
        END

        // Set canonical name and delete e2
        SET e1.name = $canonical_name
        DELETE e2
        """
        self.execute_write(query, {
            "entity_id1": entity_id1,
            "entity_id2": entity_id2,
            "canonical_name": canonical_name
        })
        logger.info(f"Merged entities into {canonical_name}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
