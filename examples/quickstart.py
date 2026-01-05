"""QuickStart example for GraphMind GraphRAG system.

This script demonstrates:
1. Ingesting a PDF document into the knowledge graph
2. Querying with simple questions (fast path)
3. Querying with complex questions (agentic multi-hop)
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graphrag.pipeline.ingestion import GraphRAGPipeline
from graphrag.pipeline.retrieval import RetrievalChain

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Run the quickstart example."""

    print("=" * 80)
    print("GraphMind QuickStart Example")
    print("=" * 80)

    # ===== Step 1: Ingestion =====
    print("\n📥 STEP 1: Document Ingestion")
    print("-" * 80)

    # Path to the example PDF (the GraphMind architecture paper)
    pdf_path = "GraphMind_ A Full-Stack Agentic Architecture for Deep Retrieval and Multi-Hop Reasoning _ by Akash Goyal _ Nov, 2025 _ Medium.pdf"

    if not Path(pdf_path).exists():
        print(f"❌ Error: PDF not found at {pdf_path}")
        print("Please ensure the PDF file is in the current directory")
        return

    # Initialize ingestion pipeline
    print("\n🔧 Initializing ingestion pipeline...")
    pipeline = GraphRAGPipeline()

    # Ingest the document
    print(f"\n📄 Ingesting: {pdf_path}")
    print("This may take several minutes depending on document size...")
    print("The pipeline will:")
    print("  - Load and parse the PDF")
    print("  - Create semantic chunks")
    print("  - Extract entities and atomic facts using LLM")
    print("  - Generate vector embeddings")
    print("  - Store in Neo4j knowledge graph")
    print("  - Resolve duplicate entities")
    print()

    results = pipeline.ingest_documents([pdf_path])

    print("\n✅ Ingestion Complete!")
    print(f"  Documents processed: {results['documents_processed']}")
    print(f"  Chunks created: {results['chunks_created']}")
    print(f"  Entities extracted: {results['entities_extracted']}")
    print(f"  Facts extracted: {results['facts_extracted']}")
    print(f"  Status: {results['status']}")

    if results['errors']:
        print(f"\n⚠️  Errors encountered:")
        for error in results['errors']:
            print(f"    - {error}")

    pipeline.close()

    # ===== Step 2: Querying =====
    print("\n\n🔍 STEP 2: Querying the Knowledge Graph")
    print("-" * 80)

    # Initialize retrieval chain
    print("\n🔧 Initializing retrieval chain...")
    retriever = RetrievalChain()

    # Example queries
    queries = [
        {
            "question": "What is GraphRAG?",
            "expected_path": "simple - fast hybrid retrieval"
        },
        {
            "question": "How does the GraphReader agent work for multi-hop reasoning?",
            "expected_path": "complex - agentic graph traversal"
        },
        {
            "question": "What are the main components of the tech stack?",
            "expected_path": "simple - fast hybrid retrieval"
        },
    ]

    for i, query_info in enumerate(queries, 1):
        question = query_info["question"]

        print(f"\n\n{'=' * 80}")
        print(f"Query {i}: {question}")
        print(f"Expected: {query_info['expected_path']}")
        print("=" * 80)

        # Ask question
        result = retriever.answer_question(question)

        # Display results
        print(f"\n📊 Results:")
        print(f"  Path taken: {result.get('path')}")
        print(f"  Complexity: {result.get('complexity', 'N/A')}")
        print(f"  Confidence: {result.get('confidence', 0.0):.2f}")
        print(f"  Sources used: {result.get('num_sources', 0)}")

        if result.get('hop_count'):
            print(f"  Graph hops: {result['hop_count']}")

        print(f"\n💬 Answer:")
        print(f"  {result.get('answer')}")

        if result.get('sources'):
            print(f"\n📚 Top Sources:")
            for j, source in enumerate(result['sources'][:3], 1):
                print(f"  {j}. {source[:150]}...")

    retriever.close()

    print("\n\n" + "=" * 80)
    print("✅ QuickStart Complete!")
    print("=" * 80)
    print("\nYou can now:")
    print("  - Access Neo4j Browser at http://localhost:7474")
    print("  - Explore the knowledge graph")
    print("  - Try your own queries")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        print(f"\n❌ Error: {e}")
