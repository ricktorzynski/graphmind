"""Setup script to create Neo4j vector indexes and constraints."""

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

# Load environment variables
load_dotenv()


def create_vector_index(driver, index_name="fact_embeddings", dimensions=1024):
    """Create vector index for FactNode embeddings."""
    query = f"""
    CREATE VECTOR INDEX {index_name} IF NOT EXISTS
    FOR (n:FactNode) ON (n.embedding)
    OPTIONS {{indexConfig: {{
      `vector.dimensions`: {dimensions},
      `vector.similarity_function`: 'cosine'
    }}}}
    """

    with driver.session() as session:
        session.run(query)
        print(f"✓ Created vector index: {index_name}")


def create_fulltext_index(driver, index_name="fact_keywords"):
    """Create fulltext index for keyword search."""
    query = f"""
    CREATE FULLTEXT INDEX {index_name} IF NOT EXISTS
    FOR (n:FactNode) ON EACH [n.fact]
    """

    with driver.session() as session:
        session.run(query)
        print(f"✓ Created fulltext index: {index_name}")


def create_constraints(driver):
    """Create uniqueness constraints."""
    constraints = [
        "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:EntityNode) REQUIRE e.name IS UNIQUE",
        "CREATE CONSTRAINT fact_id_unique IF NOT EXISTS FOR (f:FactNode) REQUIRE f.id IS UNIQUE",
    ]

    with driver.session() as session:
        for constraint in constraints:
            session.run(constraint)
            print(f"✓ Created constraint")


def main():
    """Main setup function."""
    # Get Neo4j connection details from environment
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE", "neo4j")

    if not password:
        print("Error: NEO4J_PASSWORD not set in .env file")
        return

    print(f"Connecting to Neo4j at {uri}...")

    # Create driver
    driver = GraphDatabase.driver(uri, auth=(username, password))

    try:
        # Verify connection
        driver.verify_connectivity()
        print("✓ Connected to Neo4j successfully")

        # Create indexes and constraints
        print("\nCreating indexes and constraints...")
        dimensions = int(os.getenv("EMBEDDING_DIMENSIONS", 384))  # all-MiniLM-L6-v2 = 384 dims

        create_vector_index(driver, dimensions=dimensions)
        create_fulltext_index(driver)
        create_constraints(driver)

        print("\n✓ Neo4j setup complete!")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
