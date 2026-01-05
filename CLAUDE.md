# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GraphMind is a production-grade GraphRAG (Graph Retrieval-Augmented Generation) system that combines semantic chunking, knowledge graph construction, and agentic multi-hop reasoning to provide accurate answers to complex queries. The architecture uses intelligent routing to dynamically switch between fast vector search for simple queries and deep graph traversal for complex multi-hop reasoning.

## Core Architecture

### Three-Tier Query Processing

1. **Intelligent Router** (`retrieval_chain.py`): Classifies query complexity and routes to appropriate retrieval path
   - Simple queries → Fast Path (direct vector search)
   - Complex queries → GraphReader Agent (multi-hop reasoning)
   - Automatic fallback to hybrid retrieval if agent fails

2. **Ingestion Pipeline** (`langchain_graphrag_pipeline.py`): Transforms raw documents into knowledge graphs
   - Document loading → Semantic chunking → Entity/fact extraction → Graph indexing → Entity resolution
   - Uses LangGraph StateGraph for workflow orchestration
   - All stages must complete sequentially; no parallel execution in pipeline

3. **GraphReader Retriever** (`graph_reader_retriever.py`): Agentic core implementing thinking loop
   - Discovery → Traversal (hop_analyzer) → Evaluation → Synthesis
   - Maintains "notebook" state of accumulated facts across hops
   - Evaluates sufficiency before answering; loops if more context needed

### Data Flow

```
PDF/Documents → PyMuPDF4LLM → Chonkie (semantic chunks) → LiteLLM (entity/fact extraction)
→ Neo4j (dual storage: vectors + graph) → Dual indexing (vector + fulltext) → Query Router
→ [Fast Path: Vector Search] OR [Agentic Path: GraphReader multi-hop] → LLM synthesis → Answer
```

## Tech Stack

- **Chonkie**: Semantic chunking that preserves sentence boundaries and context
- **PyMuPDF4LLM**: PDF parsing with layout/table preservation
- **Neo4j**: Dual storage for vector embeddings (1024-dim) and graph relationships
- **LiteLLM**: Unified LLM interface (Ollama, Mistral, GPT-4) for entity extraction and reasoning
- **LangChain**: State management and workflow orchestration
- **LangSmith**: Observability and debugging of agent thought processes
- **SpaCy**: Entity resolution and deduplication using fuzzy matching

## Key Implementation Patterns

### Atomic Facts Extraction

The system extracts "atomic facts" (smallest indivisible units of information) rather than storing raw text chunks. This prevents "lost in the middle" phenomenon.

Format:
```json
{
  "atomic_facts": [
    {
      "key_elements": ["Entity1", "Entity2"],
      "atomic_fact": "Entity1 has relationship with Entity2."
    }
  ]
}
```

### Dual Indexing Strategy

Two indexes for maximum recall:
- **Vector Index**: Cosine similarity on 1024-dimensional embeddings for conceptual matches
- **Keyword Index (Fulltext)**: Lucene index for exact matches (drug names, IDs)

Neo4j vector index creation:
```cypher
CREATE VECTOR INDEX fact_embeddings IF NOT EXISTS
FOR (n:FactNode) ON (n.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1024,
  `vector.similarity_function`: 'cosine'
}}
```

### Entity Resolution

Use strict similarity threshold (0.95) with SpaCy and Levenshtein distance to merge duplicate entities ("Google", "Google Inc." → single node).

### Multi-Hop Traversal

The hop_analyzer performs undirected graph traversal:
```cypher
MATCH (f:FactNode)-[:HAS_ENTITY]->(e:EntityNode)<-[:HAS_ENTITY]-(neighbor)
WHERE f.fact IN $current_facts
RETURN DISTINCT neighbor.fact AS new_fact
```

### Confidence-Based Search Expansion

Analyze similarity scores from vector search. If max(scores) < 0.7, trigger fallback or broader search.

## Project Structure

```
src/
└── GraphRAG/
    └── Unstructured-kgpipeline-lexical/
        ├── langchain_graphrag_pipeline.py    # Ingestion workflow
        ├── graph_reader_retriever.py          # Agentic retriever (thinking loop)
        ├── retrieval_chain.py                 # Intelligent router
        ├── langchain_config.yaml              # Configuration
        └── requirements.txt
.env                                           # Environment variables (Neo4j, LLM API keys)
data/                                          # Input documents
```

## Configuration

All configuration should be centralized in `langchain_config.yaml`:
- Neo4j connection details (URI, credentials, database name)
- LLM provider settings (model names, API endpoints)
- Embedding model configuration (dimensions, provider)
- Pipeline parameters (chunk size, similarity thresholds, max hops)
- Routing thresholds (complexity classification criteria)

## Development Workflow

### Setting Up Environment

1. Install Neo4j and create vector indexes
2. Configure LiteLLM with desired model providers (Ollama for local, Mistral/GPT-4 for cloud)
3. Set environment variables in `.env` (NEO4J_URI, NEO4J_PASSWORD, LLM_API_KEY)
4. Install Python dependencies from requirements.txt

### Ingestion

Run the ingestion pipeline on new documents:
```python
pipeline = LangChainGraphRAGPipeline(config_path="langchain_config.yaml")
pipeline.ingest_documents(document_paths=["data/document.pdf"])
```

The pipeline will execute all stages sequentially. Monitor LangSmith for stage-by-stage progress.

### Querying

```python
retriever = RetrievalChain(config_path="langchain_config.yaml")
answer = retriever.answer_question("How does immunotherapy target PD-1?")
```

The router will automatically classify and route the query.

### Testing Single Components

- Test chunking: Verify Chonkie preserves semantic boundaries
- Test extraction: Validate atomic facts JSON structure
- Test graph queries: Run Cypher queries directly on Neo4j
- Test vector search: Check similarity scores and top-k results
- Test agent loops: Enable LangSmith tracing to observe hop decisions

## Critical Design Principles

### Robustness Through Fallback

Always implement graceful degradation:
- If GraphReader agent fails → fall back to hybrid retriever
- If vector search returns low confidence → expand search or trigger multi-hop
- If entity extraction fails → skip problematic chunk, continue pipeline

### Traceability

Every answer must be traceable to specific graph paths. Log which nodes were visited during multi-hop reasoning to reduce hallucinations.

### Cost Efficiency

Use intelligent routing to avoid expensive agentic reasoning on simple queries. Reserve LLM token usage for:
- Entity/fact extraction during ingestion
- Complexity classification
- Multi-hop reasoning for complex queries only
- Final answer synthesis

### State Management

GraphReader maintains a `RetrievalState` with:
- `original_question`: User query
- `notebook`: Accumulated facts from hops
- `visited_facts`: Prevent revisiting same nodes
- `hop_count`: Limit traversal depth
- `evaluation_result`: Agent's decision (sufficient/hop_more/deepdive)

## Common Pitfalls

1. **Chunking too large**: Use Chonkie's semantic chunking, not fixed-size splits
2. **Skipping entity resolution**: Always deduplicate entities to prevent fragmented graph
3. **Ignoring similarity scores**: Check confidence thresholds; low scores indicate poor matches
4. **Unlimited hops**: Set max_hops limit (typically 3-5) to prevent infinite loops
5. **Missing fallback**: Always implement hybrid retriever fallback for agent failures
6. **Hardcoded prompts**: Externalize all LLM prompts to config for easy tuning

## Neo4j Graph Schema

- **FactNode**: Stores atomic facts with embeddings
  - Properties: `fact` (text), `embedding` (vector), `source_chunk_id`
- **EntityNode**: Represents deduplicated entities
  - Properties: `name` (canonical), `aliases` (list)
- **Relationships**:
  - `(FactNode)-[:HAS_ENTITY]->(EntityNode)`: Links facts to entities
  - `(FactNode)-[:NEXT_CHUNK]->(FactNode)`: Preserves document sequence

## LangGraph Workflow Nodes

### Ingestion Pipeline Nodes
1. `document_loader`: Load PDFs/documents
2. `text_chunker`: Semantic chunking with Chonkie
3. `entity_extractor`: Extract entities from chunks
4. `fact_extractor`: Extract atomic facts
5. `fact_writer`: Write to Neo4j
6. `vector_indexer`: Create vector embeddings and indexes
7. `entity_resolver`: Deduplicate entities with fuzzy matching

### GraphReader Retrieval Nodes
1. `initial_discovery`: Vector search to find entry points
2. `hop_analyzer`: Traverse graph to find related facts
3. `context_manager`: Maintain notebook of accumulated facts
4. `evaluate_answer`: Decide if sufficient or need more hops
5. `compile_final_answer`: Synthesize facts into coherent response

## Performance Considerations

- Vector search on 1024-dim embeddings is fast (milliseconds)
- Multi-hop queries may take seconds depending on hop count
- Entity resolution during ingestion is CPU-intensive; consider batching
- Neo4j queries should use indexes; monitor with EXPLAIN/PROFILE
- LLM calls are the primary latency bottleneck; cache when possible

## Observability

Use LangSmith to trace:
- Which facts were discovered in initial_discovery
- Hop decisions and traversal paths in hop_analyzer
- Evaluation decisions (sufficient/hop_more/deepdive)
- Final context compilation and answer synthesis

Log similarity scores, hop counts, and fallback triggers for debugging.
