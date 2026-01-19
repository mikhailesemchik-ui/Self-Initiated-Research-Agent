# Research Agent

A research discovery tool that aggregates papers from arXiv, OpenAlex, and Semantic Scholar, then ranks and clusters them to help you find relevant research faster.

---

## 🚀 Local Quickstart (Docker)

```bash
docker compose up --build
```

- **Web UI**: [http://localhost:8000](http://localhost:8000)
- **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

> No live demo is currently maintained. Run locally with Docker.

---

## 📸 Screenshots

<table>
  <tr>
    <td><img src="assets/screenshots/search.png" alt="Search" width="480"/></td>
    <td><img src="assets/screenshots/rank-config.png" alt="Ranking Configuration" width="480"/></td>
  </tr>
  <tr>
    <td align="center"><em>Search papers from multiple academic sources</em></td>
    <td align="center"><em>Configure ranking weights (relevance, recency, citations)</em></td>
  </tr>
  <tr>
    <td><img src="assets/screenshots/rank.png" alt="Ranked Papers" width="480"/></td>
    <td><img src="assets/screenshots/cluster.png" alt="Topic Clusters" width="480"/></td>
  </tr>
  <tr>
    <td align="center"><em>Ranked papers with normalized scores</em></td>
    <td align="center"><em>Auto-detected topic clusters</em></td>
  </tr>
</table>

---

## ✨ Features

- **Multi-Source Search** — Aggregate papers from arXiv, OpenAlex, and Semantic Scholar with automatic deduplication
- **Configurable Ranking** — Score papers by relevance, recency, and citations with adjustable weights
- **Topic Clustering** — Group papers using k-means with automatic cluster detection via silhouette score
- **Research Synthesis** — Generate keyword summaries and identify research gaps
- **Query Refinement** — Interactive clarifying questions to narrow down searches
- **Export Options** — Download results as Markdown, CSV, or PDF

---

## 🛠️ Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Backend** | FastAPI, Pydantic v2, HTMX |
| **ML** | SentenceTransformers, scikit-learn, ChromaDB |
| **Testing** | pytest (~500 tests, 79% coverage), Playwright E2E |
| **Tooling** | UV, Ruff, MyPy, Docker |

---

<details>
<summary>📁 Project Structure</summary>

```
src/research_agent/
├── api/                 # FastAPI routes and error handlers
├── external/            # arXiv, Semantic Scholar, OpenAlex clients
├── features/
│   ├── clustering/      # K-means topic clustering
│   ├── ranking/         # Paper scoring algorithms
│   ├── synthesis/       # Report generation
│   └── agent/           # Query refinement
├── embeddings/          # Vector store (ChromaDB)
├── models/              # Pydantic schemas
├── web/                 # HTMX web interface
└── main.py              # Application entry point
```

</details>

<details>
<summary>🔧 Manual Setup (without Docker)</summary>

**Prerequisites:** Python 3.11+, [UV](https://github.com/astral-sh/uv)

```bash
# Install dependencies
uv sync

# Run development server
uv run uvicorn research_agent.main:app --reload --port 8000
```

Or use Make:

```bash
make install
make dev
```

</details>

<details>
<summary>🔐 Environment Variables</summary>

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDINGS_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence embedding model |
| `S2_API_KEY` | *(empty)* | Semantic Scholar API key (optional, for higher rate limits) |
| `DATABASE_PATH` | `data/research_agent.db` | SQLite database location |
| `CHROMA_PATH` | `data/chroma` | Vector store location |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

> **Note:** arXiv and OpenAlex APIs require no authentication.

</details>

<details>
<summary>🧪 Testing</summary>

```bash
make test           # Run all tests
make test-cov       # Run with HTML coverage report
make lint           # Check code style (Ruff)
make format         # Format code
make typecheck      # Run MyPy
```

</details>

<details>
<summary>📝 API Endpoints</summary>

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/search` | POST | Search papers across sources |
| `/api/rank` | POST | Rank papers by weighted criteria |
| `/api/cluster` | POST | Cluster papers by topic |
| `/api/report` | POST | Generate synthesis report |
| `/api/health` | GET | Health check |

Full API documentation available at [http://localhost:8000/docs](http://localhost:8000/docs)

</details>

<details>
<summary>🔍 Troubleshooting</summary>

| Issue | Solution |
|-------|----------|
| Citation counts show 0 | arXiv doesn't provide citation data; use Semantic Scholar or OpenAlex |
| Semantic Scholar rate limited | Add `S2_API_KEY` to `.env` for higher limits |
| Slow first search | Embedding model downloads on first run (~100MB) |
| Docker build fails | Ensure Docker has sufficient memory (4GB+ recommended) |

</details>

---

## 📄 License

MIT
