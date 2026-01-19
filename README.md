# Research Agent

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/mikhailesemchik-ui/Self-Initiated-Research-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mikhailesemchik-ui/Self-Initiated-Research-Agent/actions/workflows/ci.yml)

**Discover, rank, cluster, and synthesize research papers from multiple academic sources.**

Research Agent aggregates papers from arXiv, OpenAlex, and Semantic Scholar, then applies ML-based ranking and clustering to help you find the most relevant research faster.

## Key Features

- **Multi-source aggregation** - Fetch papers from arXiv, OpenAlex, and Semantic Scholar with automatic deduplication
- **Configurable ranking** - Score papers by relevance, recency, and citations with adjustable weights
- **Topic clustering** - Group papers by theme using k-means with automatic cluster detection
- **Research synthesis** - Generate keyword summaries and identify research gaps
- **Interactive refinement** - Clarifying questions to narrow down your search
- **Export options** - Download results as Markdown, CSV, or PDF

## Demo

The web interface runs locally at `http://localhost:8000`

**Search & Discovery**
![Search results showing papers from arXiv and OpenAlex](assets/screenshots/search.png)

**Rank & Cluster**
![Ranked papers with relevance scores and clustering](assets/screenshots/rank.png)

![Identified topic clusters](assets/screenshots/cluster.png)

## Quick Start

### Option 1: Docker (Recommended)

```bash
docker compose up -d
```

Open [http://localhost:8000](http://localhost:8000)

### Option 2: Local Development

```bash
# Install dependencies
uv sync

# Run the server
uv run uvicorn research_agent.main:app --reload --port 8000
```

**URLs:**
- Web UI: [http://localhost:8000](http://localhost:8000)
- API Docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## Configuration

Copy `.env.example` to `.env` and customize as needed:

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDINGS_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence embedding model |
| `S2_API_KEY` | (empty) | Semantic Scholar API key (optional, for higher rate limits) |
| `DATABASE_PATH` | `data/research_agent.db` | SQLite database location |
| `CHROMA_PATH` | `data/chroma` | Vector store location |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

arXiv and OpenAlex APIs require no authentication.

## Architecture

```
src/research_agent/
├── api/                 # FastAPI routes
├── external/            # arXiv, Semantic Scholar, OpenAlex clients
├── features/
│   ├── clustering/      # K-means topic clustering
│   ├── ranking/         # Paper scoring
│   ├── synthesis/       # Report generation
│   └── agent/           # Query refinement
├── embeddings/          # Vector store (Chroma)
├── models/              # Pydantic schemas
├── web/                 # HTMX web interface
└── main.py
```

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/search` | POST | Search papers across sources |
| `/api/rank` | POST | Rank papers by weighted criteria |
| `/api/cluster` | POST | Cluster papers by topic |
| `/api/report` | POST | Generate synthesis report |
| `/api/health` | GET | Health check |

Full API documentation: [http://localhost:8000/docs](http://localhost:8000/docs)

## Development

```bash
make test       # Run tests (~500 tests, 79% coverage)
make lint       # Check code style (Ruff)
make format     # Format code
make typecheck  # Run MyPy
```

**Tech Stack:** FastAPI, Pydantic v2, SentenceTransformers, scikit-learn, ChromaDB, pytest, Playwright

## Notes

- **Citation counts** may show as 0 for arXiv papers (arXiv doesn't provide citation data)
- **Semantic Scholar** has rate limits without an API key; results may be limited
- **Ranking scores** are heuristic-based, combining semantic similarity with metadata
- **Clustering** uses silhouette score to auto-detect the optimal number of clusters

## License

MIT
