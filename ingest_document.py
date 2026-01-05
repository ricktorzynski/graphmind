"""Ingest a document into the GraphMind knowledge graph."""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from graphrag.pipeline.ingestion import GraphRAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Ingest the ARL-JAIC document."""

    print("=" * 80)
    print("GraphMind Document Ingestion")
    print("=" * 80)

    # Document path
    doc_path = "data/ARL-JAIC - Avalanche Past Performance 1.pdf"

    if not Path(doc_path).exists():
        print(f"❌ Error: Document not found at {doc_path}")
        return 1

    print(f"\n📄 Document: {doc_path}")
    print(f"📊 Size: {Path(doc_path).stat().st_size / 1024:.1f} KB")

    # Initialize pipeline
    print("\n🔧 Initializing GraphRAG pipeline...")
    print("  - Loading configuration")
    print("  - Connecting to Neo4j")
    print("  - Initializing LLM (Ollama)")
    print("  - Loading embedding model")
    print("  - Loading SpaCy NLP model")

    try:
        pipeline = GraphRAGPipeline()
    except Exception as e:
        print(f"\n❌ Failed to initialize pipeline: {e}")
        logger.error("Pipeline initialization failed", exc_info=True)
        return 1

    # Run ingestion
    print("\n" + "=" * 80)
    print("Starting Ingestion Pipeline")
    print("=" * 80)
    print("\nThis will take several minutes. The pipeline will:")
    print("  1. 📖 Load and parse the PDF")
    print("  2. ✂️  Create semantic chunks (preserving context)")
    print("  3. 🏷️  Extract entities (using LLM)")
    print("  4. 📝 Extract atomic facts (using LLM)")
    print("  5. 🧮 Generate vector embeddings")
    print("  6. 💾 Store in Neo4j knowledge graph")
    print("  7. 🔄 Resolve duplicate entities")
    print("\nPlease wait...\n")

    try:
        results = pipeline.ingest_documents([doc_path])
    except Exception as e:
        print(f"\n❌ Ingestion failed: {e}")
        logger.error("Ingestion failed", exc_info=True)
        pipeline.close()
        return 1

    # Display results
    print("\n" + "=" * 80)
    print("✅ Ingestion Complete!")
    print("=" * 80)

    print(f"\n📊 Results:")
    print(f"  Status: {results['status']}")
    print(f"  Documents processed: {results['documents_processed']}")
    print(f"  Chunks created: {results['chunks_created']}")
    print(f"  Entities extracted: {results['entities_extracted']}")
    print(f"  Facts extracted: {results['facts_extracted']}")

    if results.get('errors'):
        print(f"\n⚠️  Errors encountered ({len(results['errors'])}):")
        for error in results['errors']:
            print(f"    - {error}")

    pipeline.close()

    print("\n" + "=" * 80)
    print("Next Steps:")
    print("=" * 80)
    print("  1. View the knowledge graph:")
    print("     → Open Neo4j Browser: http://localhost:7474")
    print("     → Login: neo4j / graphmind123")
    print("     → Run: MATCH (n) RETURN n LIMIT 25")
    print()
    print("  2. Query the document:")
    print("     → python query_document.py")
    print()

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
