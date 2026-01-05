# GraphMind Application Dockerfile

FROM python:3.12-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv and verify in single layer
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    /root/.local/bin/uv --version

# Add uv to PATH for subsequent layers
ENV PATH="/root/.local/bin:${PATH}"

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Create virtual environment and install dependencies in one layer
RUN uv venv /app/.venv && \
    uv pip install pip && \
    uv pip install -e ".[dev]"

# Add venv to PATH
ENV PATH="/app/.venv/bin:${PATH}"

# Download SpaCy model using venv python
RUN python -m spacy download en_core_web_sm

# Copy application code
COPY . .

# Create directories
RUN mkdir -p data logs

# Expose port (if running as API in the future)
EXPOSE 8000

# Default command (can be overridden in docker-compose)
CMD ["python", "-m", "graphrag"]
