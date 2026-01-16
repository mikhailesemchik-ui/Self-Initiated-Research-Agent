# Research Agent

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A research agent that discovers, ranks, clusters, and synthesizes research papers from arXiv and Semantic Scholar.

## Features

- **Multi-Source Search**: Fetch papers from arXiv and Semantic Scholar APIs
- **Intelligent Ranking**: Score papers using relevance, recency, and citation metrics
- **Topic Clustering**: Automatically group papers by topic using k-means
- **Research Synthesis**: Generate synthesis reports and identify research gaps
- **Query Refinement**: Interactive clarifying questions to refine searches
- **Export**: Export results to Markdown, CSV, and PDF formats
- **Vector Search**: Semantic search using sentence embeddings (Chroma)

## Quick Start

### Local Development

```bash
# Install dependencies
uv sync

# Run the server
uv run uvicorn research_agent.main:app --reload --port 8000
```

### Docker

```bash
docker compose up -d
```

App available at `http://localhost:8000`

## Architecture

```
src/research_agent/
├── api/                 # FastAPI routes and error handlers
├── external/            # arXiv, Semantic Scholar, OpenAlex clients
├── features/
│   ├── agent/          # Query refinement
│   ├── clustering/     # K-means clustering
│   ├── export/         # MD, CSV, PDF export
│   ├── processing/     # Text sanitization pipeline
│   ├── ranking/        # Paper scoring
│   ├── relevance/      # Relevance gating
│   ├── synthesis/      # Report generation
│   └── ui/             # Gradio UI modules (deprecated)
├── embeddings/         # Vector store (Chroma)
├── models/             # Pydantic models
├── web/                # HTMX web interface
└── main.py             # Application entry
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `POST /api/search` | Search papers |
| `POST /api/rank` | Rank papers |
| `POST /api/cluster` | Cluster by topic |
| `POST /api/report` | Generate synthesis |
| `GET /api/health` | Health check |

API docs: `http://localhost:8000/docs`

## Development

```bash
make test       # Run tests
make lint       # Check code style
make format     # Format code
```

## Tech Stack

- **Backend**: FastAPI, Pydantic v2
- **ML**: SentenceTransformers, scikit-learn, Chroma
- **Testing**: pytest (500 tests, 79% coverage), Playwright E2E
- **Tools**: UV, Ruff, MyPy, Docker

## Key Algorithms

**Ranking**: Weighted combination of semantic relevance, recency, and citations

**Clustering**: K-means with automatic k selection via silhouette score

**Synthesis**: Keyword extraction and gap identification (no LLM hallucination)

## License

MIT
