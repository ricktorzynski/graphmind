"""Query the ingested document using the GraphMind system."""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from graphrag.pipeline.retrieval import RetrievalChain

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Run interactive query loop."""

    print("=" * 80)
    print("GraphMind Query Interface")
    print("=" * 80)
    print("\nInitializing retrieval system...")
    print("  - Connecting to Neo4j")
    print("  - Loading embedding model")
    print("  - Initializing LLM")
    print()

    try:
        retrieval_chain = RetrievalChain()
    except Exception as e:
        print(f"\n❌ Failed to initialize retrieval system: {e}")
        logger.error("Initialization failed", exc_info=True)
        return 1

    print("✅ System ready!")
    print("\n" + "=" * 80)
    print("Ask questions about your document")
    print("=" * 80)
    print("\nExample questions:")
    print("  - What is the Avalanche program?")
    print("  - What technologies were used in the project?")
    print("  - Who were the key stakeholders?")
    print("  - What were the main achievements?")
    print("\nType 'exit' or 'quit' to exit")
    print("Type 'simple' or 'complex' to force a specific retrieval mode")
    print("=" * 80)
    print()

    mode = None  # None = auto-routing, "simple" = fast path, "complex" = agentic

    while True:
        try:
            # Get question from user
            question = input("\n🔍 Question: ").strip()

            if not question:
                continue

            if question.lower() in ['exit', 'quit', 'q']:
                print("\nGoodbye!")
                break

            if question.lower() == 'simple':
                mode = False
                print("✓ Forced SIMPLE mode (fast hybrid retrieval)")
                continue

            if question.lower() == 'complex':
                mode = True
                print("✓ Forced COMPLEX mode (agentic GraphReader)")
                continue

            if question.lower() == 'auto':
                mode = None
                print("✓ AUTO mode (intelligent routing)")
                continue

            # Query the system
            print("\n⏳ Processing...")
            result = retrieval_chain.answer_question(
                question,
                use_agentic=mode
            )

            # Display results
            print("\n" + "=" * 80)
            print("📊 ANSWER")
            print("=" * 80)
            print(f"\n{result['answer']}\n")

            # Show metadata
            print("-" * 80)
            print("📈 METADATA")
            print("-" * 80)
            print(f"  Route: {result['route'].upper()}")
            print(f"  Confidence: {result.get('confidence', 'N/A')}")
            print(f"  Facts used: {len(result.get('facts_used', []))}")

            if result.get('facts_used'):
                print(f"\n  Top facts:")
                for i, fact in enumerate(result['facts_used'][:3], 1):
                    score = fact.get('score', 'N/A')
                    fact_text = fact.get('fact', '')[:80] + "..." if len(fact.get('fact', '')) > 80 else fact.get('fact', '')
                    print(f"    {i}. [{score}] {fact_text}")

            if result['route'] == 'agentic' and result.get('hops'):
                print(f"  Hops traversed: {result['hops']}")

            print("=" * 80)

        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
            break
        except Exception as e:
            print(f"\n❌ Error processing question: {e}")
            logger.error("Query failed", exc_info=True)

    # Cleanup
    retrieval_chain.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nExiting...")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
