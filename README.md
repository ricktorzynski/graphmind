# GraphMind

A full-stack agentic GraphRAG architecture for deep retrieval and multi-hop reasoning.

## Overview

GraphMind is a production-grade system that combines semantic chunking, knowledge graph construction, and agentic multi-hop reasoning to provide accurate answers to complex queries. The architecture uses intelligent routing to dynamically switch between fast vector search for simple queries and deep graph traversal for complex multi-hop reasoning.

## Features

- **Intelligent Query Routing**: Automatically classifies queries and routes them to optimal retrieval paths
- **Semantic Chunking**: Uses Chonkie to preserve context and logical flow
- **Dual Indexing**: Vector embeddings + keyword search for maximum recall
- **Multi-Hop Reasoning**: GraphReader agent performs agentic graph traversal
- **Entity Resolution**: Automatic deduplication using fuzzy matching
- **Graceful Fallback**: Robust error handling with hybrid retriever fallback
- **Full Observability**: LangSmith integration for debugging agent decisions

## Architecture

```
Documents → Semantic Chunking → Entity/Fact Extraction → Neo4j (Vector + Graph)
                                                               ↓
User Query → Complexity Classification → [Fast Path] or [Agentic Multi-Hop] → Answer
```

## Prerequisites

- **Docker & Docker Compose** (recommended)
- **Ollama** installed locally on host machine ([Install Ollama](https://ollama.com/download))
  - OR -
- Python 3.10+
- Neo4j 5.15+ (with vector index support)
- LLM provider (Ollama, Mistral, or OpenAI)

## Installation

### Quick Start with Docker (Recommended)

The easiest way to get started is using Docker Compose, which sets up Neo4j, Ollama, and the GraphMind application.

#### 1. Clone the repository

```bash
git clone <repository-url>
cd graphmind
```

#### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set your Neo4j password (or use the default):
```bash
NEO4J_PASSWORD=graphmind123
```

Optionally configure LangSmith for observability:
```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
```

#### 3. Start all services

```bash
docker-compose up -d
```

This will start:
- **Neo4j** on ports 7474 (HTTP) and 7687 (Bolt)
- **GraphMind** application container

**Note**: Ollama runs on your host machine and the containers will connect to it at `http://host.docker.internal:11434`.

#### 4. Install and start Ollama on your host machine

```bash
# Install Ollama (if not already installed)
# Visit https://ollama.com/download for installation instructions

# Pull the Mistral model
ollama pull mistral

# Verify Ollama is running
curl http://localhost:11434/api/tags
```

#### 5. Wait for Docker services to be ready

```bash
# Check service health
docker-compose ps

# View logs
docker-compose logs -f
```

#### 6. Set up Neo4j indexes

```bash
# Run the setup script
docker-compose exec graphmind python scripts/setup_neo4j.py
```

#### 7. Access services

- **Neo4j Browser**: http://localhost:7474 (username: `neo4j`, password: `graphmind123`)
- **Ollama API** (on host): http://localhost:11434

#### 8. Run ingestion and queries

```bash
# Copy your documents to the data directory
cp /path/to/your/documents.pdf data/

# Enter the GraphMind container
docker-compose exec graphmind bash

# Run ingestion (once implemented)
python -m graphrag ingest data/documents.pdf

# Query the system
python -m graphrag query "Your question here"
```

#### Optional: Development with Jupyter

To start Jupyter notebook for development:

```bash
docker-compose --profile dev up -d jupyter
```

Access Jupyter at http://localhost:8888

#### Stopping services

```bash
# Stop all services
docker-compose down

# Stop and remove all data
docker-compose down -v
```

---

### Manual Installation (Without Docker)

If you prefer to install without Docker:

#### 1. Clone the repository

```bash
git clone <repository-url>
cd graphmind
```

#### 2. Install dependencies using uv

```bash
# Create virtual environment
uv venv

# Activate virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -e ".[dev]"
```

#### 3. Download SpaCy model

```bash
python -m spacy download en_core_web_sm
```

#### 4. Set up Neo4j

Start a Neo4j instance (local or cloud) and create the vector index:

```cypher
CREATE VECTOR INDEX fact_embeddings IF NOT EXISTS
FOR (n:FactNode) ON (n.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1024,
  `vector.similarity_function`: 'cosine'
}}
```

Or use the setup script:

```bash
python scripts/setup_neo4j.py
```

#### 5. Configure environment

Copy the example environment file and configure your settings:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:
- Neo4j connection details
- LLM provider API keys
- LangSmith API key (optional, for observability)

#### 6. Configure pipeline

Edit `src/graphrag/pipeline/config.yaml` to customize:
- Chunk sizes and overlap
- Similarity thresholds
- Max hop count
- Model names

---

## Usage

### Ingest Documents

```python
from graphrag.pipeline.ingestion import GraphRAGPipeline

pipeline = GraphRAGPipeline(config_path="src/graphrag/pipeline/config.yaml")
pipeline.ingest_documents(["data/your_document.pdf"])
```

### Query the System

```python
from graphrag.pipeline.retrieval import RetrievalChain

retriever = RetrievalChain(config_path="src/graphrag/pipeline/config.yaml")
answer = retriever.answer_question("How does immunotherapy target PD-1?")
print(answer)
```

### Run with CLI (coming soon)

```bash
# Ingest documents
python -m graphrag ingest data/documents/

# Query
python -m graphrag query "Your question here"
```

## Development

### Run tests

```bash
pytest
```

### Format code

```bash
black src/ tests/
ruff check src/ tests/ --fix
```

### Type checking

```bash
mypy src/
```

## Project Structure

```
graphmind/
├── src/
│   └── graphrag/
│       ├── __init__.py
│       └── pipeline/
│           ├── __init__.py
│           ├── ingestion.py           # Document ingestion pipeline
│           ├── retrieval.py           # Query retrieval and routing
│           ├── graph_reader.py        # Agentic multi-hop retriever
│           └── config.yaml            # Configuration
├── tests/                             # Test suite
├── data/                              # Input documents
├── .env.example                       # Environment template
├── pyproject.toml                     # Project dependencies
├── CLAUDE.md                          # Claude Code guidance
└── README.md
```

## Configuration

Key configuration parameters in `config.yaml`:

- **chunking**: Chunk size, overlap, and strategy
- **extraction**: Entity and fact extraction prompts
- **indexing**: Vector dimensions and similarity function
- **routing**: Complexity classification thresholds
- **retrieval**: Top-k, max hops, confidence thresholds
- **models**: LLM providers and model names

## Tech Stack

- **Chonkie**: Semantic document chunking
- **PyMuPDF4LLM**: PDF parsing with layout preservation
- **Neo4j**: Graph database with vector search
- **LiteLLM**: Unified LLM interface
- **LangChain**: Workflow orchestration
- **LangGraph**: State machine for pipelines
- **LangSmith**: Agent observability
- **SpaCy**: NLP and entity resolution

## License

MIT

## Contributing

Contributions welcome! Please read the contributing guidelines before submitting PRs.

## References

- [GraphMind Article](https://medium.com/@aiwithakashgoyal/graphmind-a-full-stack-agentic-architecture-for-deep-retrieval-and-multi-hop-reasoning-3b3ed27b69d1)
- See `CLAUDE.md` for detailed architecture and implementation guidance
