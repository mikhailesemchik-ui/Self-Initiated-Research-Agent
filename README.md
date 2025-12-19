# Research Agent

A self-initiated research agent that discovers, ranks, clusters, and synthesizes research papers from arXiv and Semantic Scholar. Built with FastAPI and Gradio for an interactive research experience.

## Features

- **Multi-Source Search**: Fetch papers from both arXiv and Semantic Scholar APIs
- **Intelligent Ranking**: Score papers using weighted relevance, recency, and citation metrics
- **Topic Clustering**: Automatically group papers by topic using k-means clustering
- **Research Synthesis**: Generate comprehensive synthesis reports and identify research gaps
- **Query Refinement**: Interactive clarifying questions to refine your search
- **Export Capabilities**: Export results to Markdown, CSV, and PDF formats
- **Vector Search**: Semantic search using sentence embeddings and Chroma vector store

## Architecture

```
src/research_agent/
├── api/                    # FastAPI routes and error handlers
├── config.py              # Application configuration
├── database/              # SQLite schema and connection management
├── embeddings/            # Sentence transformers and vector store
├── external/              # arXiv and S2 API clients
├── features/
│   ├── agent/            # Query refinement (clarifier + refiner)
│   ├── clustering/       # K-means clustering with auto-k selection
│   ├── export/           # MD, CSV, PDF exporters
│   ├── ranking/          # Paper scoring and normalization
│   └── synthesis/        # Report generation and gap finding
├── models/               # Pydantic models (Paper, Cluster, Report)
├── ui/                   # Gradio interface and state management
├── app.py                # Gradio UI application
└── main.py               # FastAPI application
```

## Installation

### Prerequisites

- Python 3.11+
- [UV](https://github.com/astral-sh/uv) package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd Self-Initiated-Research-Agent
```

2. Install dependencies using UV:
```bash
uv sync
```

3. Install the package in editable mode:
```bash
uv pip install -e .
```

4. Create environment file:
```bash
cp .env.example .env
```

5. (Optional) Configure your .env file:
```bash
# Edit .env to customize settings
EMBEDDINGS_MODEL=BAAI/bge-small-en-v1.5
S2_API_KEY=your_semantic_scholar_api_key  # Optional
LOG_LEVEL=INFO
```

## Usage

### Run the Gradio UI

```bash
uv run python -m research_agent.app
```

The UI will be available at `http://localhost:7860`

### Run the FastAPI Server

```bash
uv run python -m research_agent.main
```

API documentation available at `http://localhost:8000/docs`

### Using the UI

1. **Search Tab**: Enter your research query and year range to discover papers
2. **Rank & Cluster Tab**: Adjust ranking weights and cluster papers by topic
3. **Report Tab**: Generate synthesis reports and identify research gaps
4. **Clarify Tab**: Answer clarifying questions to refine your search
5. **About Tab**: Check system status and API availability

## API Endpoints

- `POST /api/search` - Search for papers from arXiv and Semantic Scholar
- `POST /api/rank` - Rank papers using weighted scoring
- `POST /api/cluster` - Cluster papers by topic
- `POST /api/report` - Generate synthesis report and research gaps
- `GET /api/health` - Health check endpoint

## Configuration

Edit `.env` to configure:

- `EMBEDDINGS_MODEL`: SentenceTransformer model for embeddings
- `ARXIV_BASE`: arXiv API base URL
- `S2_BASE`: Semantic Scholar API base URL
- `S2_API_KEY`: Semantic Scholar API key (optional)
- `DATABASE_PATH`: SQLite database path
- `CHROMA_PATH`: Chroma vector store path
- `LOG_LEVEL`: Logging level (DEBUG, INFO, WARNING, ERROR)
- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 7860)

## Development

### Run Tests

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=src --cov-report=html

# Run specific test file
uv run pytest src/research_agent/features/ranking/tests/test_scorer.py -v
```

### Code Quality

```bash
# Format code
uv run ruff format .

# Lint code
uv run ruff check .

# Fix linting issues
uv run ruff check --fix .
```

## Tech Stack

- **Framework**: FastAPI (API), Gradio (UI)
- **Embeddings**: SentenceTransformers (BAAI/bge-small-en-v1.5)
- **Vector Store**: Chroma
- **Database**: SQLite
- **APIs**: arXiv, Semantic Scholar
- **Testing**: pytest, pytest-asyncio, pytest-mock
- **Code Quality**: ruff (formatting + linting)
- **Package Manager**: UV

## Key Algorithms

### Ranking

Papers are scored using weighted combination of:
- **Relevance**: Cosine similarity between query and paper embeddings
- **Recency**: Normalized publication year (linear)
- **Citations**: Log-normalized citation count

Total score = `w_rel * relevance + w_recency * recency + w_cite * citations`

Default weights: relevance=0.6, recency=0.2, citations=0.2

### Clustering

K-means clustering with automatic k selection using silhouette score:
- Range: 2 to sqrt(n_papers)
- Optimizes for best cluster separation
- Generates topic labels from common keywords

### Synthesis

Keyword-based synthesis (no LLM to prevent hallucination):
- Extracts top keywords from abstracts
- Groups by topic clusters
- Identifies research gaps: temporal, citation, domain

## Export Formats

- **Markdown**: Complete report with synthesis, gaps, and top papers
- **CSV**: Structured paper data with scores and metadata
- **PDF**: Markdown report converted to PDF (requires `markdown-pdf`)

To enable PDF export, install markdown-pdf:
```bash
npm install -g markdown-pdf
```

## Limitations

- **S2 API**: May be unavailable; graceful fallback to arXiv only
- **Synthesis**: Keyword-based (not LLM-generated) to ensure accuracy
- **Rate Limits**: arXiv has rate limiting (1 request per 3 seconds)
- **PDF Export**: Requires external `markdown-pdf` tool

## Troubleshooting

### Issue: S2 API unavailable

**Solution**: The system gracefully falls back to arXiv-only search. Check S2 status in the "About" tab.

### Issue: Tests failing

**Solution**: Ensure dependencies are synced:
```bash
uv sync
```

### Issue: Embeddings model not found

**Solution**: Check `EMBEDDINGS_MODEL` in `.env` matches HuggingFace model ID:
```
EMBEDDINGS_MODEL=BAAI/bge-small-en-v1.5
```

### Issue: PDF export fails

**Solution**: Install markdown-pdf globally:
```bash
npm install -g markdown-pdf
```

## Contributing

1. Follow CLAUDE.md coding guidelines
2. Write tests for new features (aim for 60%+ coverage)
3. Use `ruff` for formatting and linting
4. Keep files under 500 lines, functions under 50 lines
5. Add type hints and docstrings

## License

[Add your license here]

## Contact

[Add your contact information here]
