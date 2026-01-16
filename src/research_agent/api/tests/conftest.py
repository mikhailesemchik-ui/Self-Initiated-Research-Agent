"""Fixtures for API integration tests."""

from datetime import datetime
from typing import TYPE_CHECKING, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

    from research_agent.models.cluster import TopicCluster
    from research_agent.models.paper import Paper, ScoredPaper


@pytest.fixture
def client() -> Generator["TestClient", None, None]:
    """Create a test client for the FastAPI app."""
    from fastapi.testclient import TestClient

    from research_agent.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_paper() -> "Paper":
    """Create a sample paper for testing."""
    from research_agent.models.paper import Paper

    return Paper(
        paper_id="arxiv:2301.00001",
        title="Test Paper on Machine Learning",
        abstract="This is a test abstract about machine learning and neural networks.",
        year=2023,
        url="https://arxiv.org/abs/2301.00001",
        citations=100,
        source="arxiv",
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )


@pytest.fixture
def sample_papers() -> list["Paper"]:
    """Create a list of sample papers for testing."""
    from research_agent.models.paper import Paper

    return [
        Paper(
            paper_id=f"arxiv:2301.0000{i}",
            title=f"Test Paper {i} on Machine Learning",
            abstract=f"Abstract {i} about machine learning research.",
            year=2023 - i,
            url=f"https://arxiv.org/abs/2301.0000{i}",
            citations=100 * i,
            source="arxiv",
        )
        for i in range(1, 6)
    ]


@pytest.fixture
def sample_scored_paper(sample_paper: "Paper") -> "ScoredPaper":
    """Create a sample scored paper for testing."""
    from research_agent.models.paper import ScoredPaper

    return ScoredPaper(
        paper_id=sample_paper.paper_id,
        title=sample_paper.title,
        abstract=sample_paper.abstract,
        year=sample_paper.year,
        url=sample_paper.url,
        citations=sample_paper.citations,
        source=sample_paper.source,
        query="machine learning",
        rel_score=0.85,
        recency_score=0.90,
        cite_score=0.70,
        total_score=0.82,
        weight_rel=0.6,
        weight_recency=0.2,
        weight_cite=0.2,
    )


@pytest.fixture
def sample_cluster() -> "TopicCluster":
    """Create a sample topic cluster for testing."""
    from research_agent.models.cluster import TopicCluster

    return TopicCluster(
        cluster_id="cluster_0",
        label="Machine Learning Foundations",
        paper_ids=["arxiv:2301.00001", "arxiv:2301.00002", "arxiv:2301.00003"],
        query="machine learning",
    )


@pytest.fixture
def mock_arxiv_client(sample_papers: list["Paper"]) -> Generator[AsyncMock, None, None]:
    """Mock the arXiv client to return sample papers."""
    with patch("research_agent.api.routes.get_arxiv_client") as mock_get:
        mock_client = AsyncMock()
        mock_client.search.return_value = sample_papers[:2]
        mock_get.return_value = mock_client
        yield mock_client


@pytest.fixture
def mock_s2_client(sample_papers: list["Paper"]) -> Generator[AsyncMock, None, None]:
    """Mock the S2 client to return sample papers."""
    with patch("research_agent.api.routes.get_s2_client") as mock_get:
        mock_client = AsyncMock()
        mock_client.search.return_value = sample_papers[2:]
        mock_get.return_value = mock_client
        yield mock_client


@pytest.fixture
def mock_vector_store(sample_paper: "Paper") -> Generator[MagicMock, None, None]:
    """Mock the vector store."""
    with patch("research_agent.api.routes.get_vector_store") as mock_get:
        mock_store = MagicMock()
        mock_store.add_papers.return_value = None
        mock_store.get_metadata.return_value = {
            "title": sample_paper.title,
            "abstract": sample_paper.abstract,
            "year": sample_paper.year,
            "url": sample_paper.url,
            "citations": sample_paper.citations,
            "source": sample_paper.source,
        }
        mock_get.return_value = mock_store
        yield mock_store


@pytest.fixture
def mock_scorer(sample_scored_paper: "ScoredPaper") -> Generator[MagicMock, None, None]:
    """Mock the scorer."""
    with patch("research_agent.api.routes.get_scorer") as mock_get:
        mock_scorer_obj = MagicMock()
        mock_scorer_obj.score_papers.return_value = [sample_scored_paper]
        mock_get.return_value = mock_scorer_obj
        yield mock_scorer_obj


@pytest.fixture
def mock_clusterer(sample_cluster: "TopicCluster") -> Generator[MagicMock, None, None]:
    """Mock the clusterer."""
    with patch("research_agent.api.routes.get_clusterer") as mock_get:
        mock_clusterer_obj = MagicMock()
        mock_clusterer_obj.cluster_papers.return_value = [sample_cluster]
        mock_get.return_value = mock_clusterer_obj
        yield mock_clusterer_obj


@pytest.fixture
def mock_all_dependencies(
    mock_arxiv_client: AsyncMock,
    mock_s2_client: AsyncMock,
    mock_vector_store: MagicMock,
    mock_scorer: MagicMock,
    mock_clusterer: MagicMock,
) -> dict:
    """Combined fixture for all mocked dependencies."""
    return {
        "arxiv": mock_arxiv_client,
        "s2": mock_s2_client,
        "vector_store": mock_vector_store,
        "scorer": mock_scorer,
        "clusterer": mock_clusterer,
    }
