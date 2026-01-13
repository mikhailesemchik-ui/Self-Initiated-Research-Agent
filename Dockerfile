# =============================================================================
# Self-Initiated Research Agent - Simple Dockerfile (Windows-compatible)
# =============================================================================
# Single-stage build optimized for stability on Windows Docker Desktop
# =============================================================================

FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install UV
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set working directory
WORKDIR /app

# Copy all files
COPY . .

# Install dependencies using UV (this will handle everything)
ENV UV_COMPILE_BYTECODE=1
RUN uv sync --no-dev

# Set environment variables
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    DATABASE_PATH=/app/data/research_agent.db \
    CHROMA_PATH=/app/data/chroma

# Create data directory
RUN mkdir -p /app/data

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Run the application
CMD ["uvicorn", "research_agent.main:app", "--host", "0.0.0.0", "--port", "8000"]
