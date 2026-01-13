# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Docker support with multi-stage Dockerfile
- Docker Compose for local development and production
- Nginx reverse proxy configuration
- GitHub Actions CI/CD workflows
- Pre-commit hooks for code quality
- Contributing guidelines and templates

## [0.1.0] - 2024-01-13

### Added
- Initial MVP release
- Multi-source paper search (arXiv, Semantic Scholar)
- Intelligent paper ranking with weighted scoring
- K-means clustering with automatic topic labeling
- Research synthesis and gap identification
- Query refinement with clarifying questions
- Export to Markdown, CSV, and PDF formats
- Vector search using sentence embeddings (Chroma)
- FastAPI REST API
- HTMX + Tailwind web frontend
- Gradio UI (legacy)
- Comprehensive test suite (179 tests, 69% coverage)
- E2E tests with Playwright

### Technical
- Python 3.11+ with full type hints
- Pydantic v2 for data validation
- UV for package management
- Ruff for linting and formatting
- MyPy for static type checking

[Unreleased]: https://github.com/YOUR_USERNAME/Self-Initiated-Research-Agent/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/YOUR_USERNAME/Self-Initiated-Research-Agent/releases/tag/v0.1.0
