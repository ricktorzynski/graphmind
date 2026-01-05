.PHONY: help build up down logs shell setup-neo4j test clean

# Default target
help:
	@echo "GraphMind Docker Commands"
	@echo "========================="
	@echo "make build         - Build Docker images"
	@echo "make up            - Start all services"
	@echo "make down          - Stop all services"
	@echo "make logs          - View logs from all services"
	@echo "make shell         - Open shell in GraphMind container"
	@echo "make setup-neo4j   - Set up Neo4j indexes and constraints"
	@echo "make test          - Run tests"
	@echo "make clean         - Stop services and remove volumes"
	@echo "make jupyter       - Start Jupyter notebook"
	@echo ""
	@echo "Note: Ollama must be running on the host machine (port 11434)"

# Build Docker images
build:
	docker-compose build

# Start all services
up:
	@echo "Starting services..."
	@echo "Note: Ensure Ollama is running on host (http://localhost:11434)"
	docker-compose up -d
	@echo "Waiting for services to be ready..."
	@sleep 10
	@echo "Services started. Access:"
	@echo "  Neo4j Browser: http://localhost:7474"
	@echo "  Ollama API (host): http://localhost:11434"

# Stop all services
down:
	docker-compose down

# View logs
logs:
	docker-compose logs -f

# Open shell in GraphMind container
shell:
	docker-compose exec graphmind bash

# Set up Neo4j indexes and constraints
setup-neo4j:
	@echo "Setting up Neo4j indexes and constraints..."
	docker-compose exec graphmind python scripts/setup_neo4j.py

# Run tests
test:
	docker-compose exec graphmind pytest -v

# Clean everything (including volumes)
clean:
	docker-compose down -v
	@echo "All services stopped and volumes removed"

# Start Jupyter notebook
jupyter:
	docker-compose --profile dev up -d jupyter
	@echo "Jupyter started at http://localhost:8888"

# Quick setup - build, start, and initialize
quickstart: build up
	@echo "Waiting for services to initialize..."
	@sleep 15
	@echo "Verifying Ollama is running on host..."
	@curl -s http://localhost:11434/api/tags > /dev/null || (echo "ERROR: Ollama not running on host. Please start Ollama first." && exit 1)
	@echo "Setting up Neo4j..."
	@make setup-neo4j
	@echo ""
	@echo "✓ GraphMind is ready!"
	@echo "  Neo4j Browser: http://localhost:7474 (neo4j/graphmind123)"
	@echo "  Ollama API (host): http://localhost:11434"
	@echo ""
	@echo "Make sure you have pulled the required model:"
	@echo "  ollama pull mistral"
	@echo ""
	@echo "Next steps:"
	@echo "  1. Copy your documents to ./data/"
	@echo "  2. Run: make shell"
	@echo "  3. Inside container: python -m graphrag ingest data/your_doc.pdf"
