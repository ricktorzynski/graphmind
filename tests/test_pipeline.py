"""Basic tests for GraphRAG pipeline components."""

import pytest
from graphrag.pipeline.ingestion import GraphRAGPipeline, GraphRAGState
from graphrag.pipeline.retrieval import RetrievalChain
from graphrag.pipeline.graph_reader import GraphReaderRetriever


def test_imports():
    """Test that all main components can be imported."""
    assert GraphRAGPipeline is not None
    assert RetrievalChain is not None
    assert GraphReaderRetriever is not None


def test_graphrag_state():
    """Test GraphRAGState initialization."""
    state = GraphRAGState()
    assert state.documents == []
    assert state.chunks == []
    assert state.entities == []
    assert state.atomic_facts == []


@pytest.mark.skip(reason="Requires Neo4j and LLM configuration")
def test_pipeline_initialization():
    """Test pipeline initialization with config."""
    # This test requires actual configuration
    # Skip until Neo4j and LLM are configured
    pipeline = GraphRAGPipeline(config_path="src/graphrag/pipeline/config.yaml")
    assert pipeline is not None


@pytest.mark.skip(reason="Requires Neo4j and LLM configuration")
def test_retrieval_initialization():
    """Test retrieval chain initialization."""
    # This test requires actual configuration
    # Skip until Neo4j and LLM are configured
    retriever = RetrievalChain(config_path="src/graphrag/pipeline/config.yaml")
    assert retriever is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
