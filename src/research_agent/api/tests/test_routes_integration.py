"""Integration tests for API routes."""

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

    from research_agent.models.cluster import TopicCluster
    from research_agent.models.paper import Paper, ScoredPaper


class TestHealthEndpoint:
    """Tests for /api/health endpoint."""

    def test_health_check_returns_healthy(self, client: "TestClient"):
        """Test that health endpoint returns healthy status."""
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}

    def test_health_check_method_not_allowed(self, client: "TestClient"):
        """Test that POST to health endpoint is not allowed."""
        response = client.post("/api/health")
        assert response.status_code == 405


class TestSearchEndpoint:
    """Tests for /api/search endpoint."""

    def test_search_returns_papers(
        self,
        client: "TestClient",
        sample_papers: list["Paper"],
        mock_arxiv_client: AsyncMock,
        mock_s2_client: AsyncMock,
        mock_vector_store: MagicMock,
    ):
        """Test successful search returns papers."""
        response = client.post(
            "/api/search",
            json={"query": "machine learning", "limit": 50},
        )
        assert response.status_code == 200
        data = response.json()
        assert "papers" in data
        assert "count" in data
        assert data["query"] == "machine learning"
        assert "arxiv" in data["sources"]
        assert "s2" in data["sources"]

    def test_search_with_year_range(
        self,
        client: "TestClient",
        mock_arxiv_client: AsyncMock,
        mock_s2_client: AsyncMock,
        mock_vector_store: MagicMock,
    ):
        """Test search with year range filter."""
        response = client.post(
            "/api/search",
            json={"query": "neural networks", "years": [2020, 2023], "limit": 30},
        )
        assert response.status_code == 200
        mock_arxiv_client.search.assert_called_once()
        call_kwargs = mock_arxiv_client.search.call_args.kwargs
        assert call_kwargs["start_year"] == 2020
        assert call_kwargs["end_year"] == 2023

    def test_search_empty_query_validation_error(self, client: "TestClient"):
        """Test that empty query returns validation error."""
        response = client.post(
            "/api/search",
            json={"query": "", "limit": 50},
        )
        assert response.status_code == 422

    def test_search_invalid_limit_validation_error(self, client: "TestClient"):
        """Test that invalid limit returns validation error."""
        response = client.post(
            "/api/search",
            json={"query": "test", "limit": 500},
        )
        assert response.status_code == 422

    def test_search_year_range_wrong_length(self, client: "TestClient"):
        """Test that year range with wrong length returns validation error."""
        response = client.post(
            "/api/search",
            json={"query": "test", "years": [2020]},
        )
        # Year range should have exactly 2 elements
        assert response.status_code == 422

    def test_search_no_papers_found_returns_404(
        self,
        client: "TestClient",
        mock_vector_store: MagicMock,
    ):
        """Test that 404 is returned when no papers found."""
        with patch("research_agent.api.routes.get_arxiv_client") as mock_arxiv:
            with patch("research_agent.api.routes.get_s2_client") as mock_s2:
                mock_arxiv.return_value.search = AsyncMock(return_value=[])
                mock_s2.return_value.search = AsyncMock(return_value=[])
                response = client.post(
                    "/api/search",
                    json={"query": "nonexistent topic xyz123"},
                )
                assert response.status_code == 404


class TestRankEndpoint:
    """Tests for /api/rank endpoint."""

    def test_rank_returns_scored_papers(
        self,
        client: "TestClient",
        mock_vector_store: MagicMock,
        mock_scorer: MagicMock,
        sample_scored_paper: "ScoredPaper",
    ):
        """Test successful ranking returns scored papers."""
        response = client.post(
            "/api/rank",
            json={
                "query": "machine learning",
                "paper_ids": ["arxiv:2301.00001"],
                "k": 10,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "scored_papers" in data
        assert "count" in data
        assert "weights_used" in data

    def test_rank_with_custom_weights(
        self,
        client: "TestClient",
        mock_vector_store: MagicMock,
        mock_scorer: MagicMock,
    ):
        """Test ranking with custom weights."""
        response = client.post(
            "/api/rank",
            json={
                "query": "deep learning",
                "paper_ids": ["arxiv:2301.00001"],
                "weights": {"rel": 0.7, "recency": 0.2, "cite": 0.1},
                "k": 5,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["weights_used"]["rel"] == 0.7
        assert data["weights_used"]["recency"] == 0.2
        assert data["weights_used"]["cite"] == 0.1

    def test_rank_empty_paper_ids_validation_error(self, client: "TestClient"):
        """Test that empty paper_ids returns validation error."""
        response = client.post(
            "/api/rank",
            json={"query": "test", "paper_ids": [], "k": 10},
        )
        assert response.status_code == 422

    def test_rank_invalid_k_value(self, client: "TestClient"):
        """Test that invalid k value returns validation error."""
        response = client.post(
            "/api/rank",
            json={
                "query": "test",
                "paper_ids": ["id1"],
                "k": 200,
            },
        )
        # k > 100 should return 422
        assert response.status_code == 422

    def test_rank_papers_not_found(
        self,
        client: "TestClient",
    ):
        """Test that 404 is returned when papers not found."""
        with patch("research_agent.api.routes.get_vector_store") as mock_get:
            mock_store = MagicMock()
            mock_store.get_metadata.return_value = None
            mock_get.return_value = mock_store
            response = client.post(
                "/api/rank",
                json={"query": "test", "paper_ids": ["nonexistent"]},
            )
            assert response.status_code == 404


class TestClusterEndpoint:
    """Tests for /api/cluster endpoint."""

    def test_cluster_returns_clusters(
        self,
        client: "TestClient",
        mock_clusterer: MagicMock,
        sample_cluster: "TopicCluster",
    ):
        """Test successful clustering returns clusters."""
        response = client.post(
            "/api/cluster",
            json={
                "paper_ids": ["id1", "id2", "id3"],
                "query": "machine learning",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "clusters" in data
        assert "count" in data
        assert data["method"] == "kmeans"

    def test_cluster_with_n_clusters(
        self,
        client: "TestClient",
        mock_clusterer: MagicMock,
    ):
        """Test clustering with specified number of clusters."""
        response = client.post(
            "/api/cluster",
            json={
                "paper_ids": ["id1", "id2", "id3", "id4", "id5"],
                "query": "deep learning",
                "n": 3,
            },
        )
        assert response.status_code == 200
        mock_clusterer.cluster_papers.assert_called_once()
        call_kwargs = mock_clusterer.cluster_papers.call_args.kwargs
        assert call_kwargs["n_clusters"] == 3

    def test_cluster_insufficient_papers_validation_error(self, client: "TestClient"):
        """Test that fewer than 3 papers returns validation error."""
        response = client.post(
            "/api/cluster",
            json={
                "paper_ids": ["id1", "id2"],
                "query": "test",
            },
        )
        assert response.status_code == 422

    def test_cluster_invalid_n_clusters(self, client: "TestClient"):
        """Test that invalid n_clusters returns validation error."""
        response = client.post(
            "/api/cluster",
            json={
                "paper_ids": ["id1", "id2", "id3"],
                "query": "test",
                "n": 25,
            },
        )
        assert response.status_code == 422


class TestReportEndpoint:
    """Tests for /api/report endpoint."""

    def test_report_empty_paper_ids_validation_error(self, client: "TestClient"):
        """Test that empty paper_ids returns validation error."""
        response = client.post(
            "/api/report",
            json={"query": "test", "paper_ids": []},
        )
        assert response.status_code == 422

    def test_report_missing_query_validation_error(self, client: "TestClient"):
        """Test that missing query returns validation error."""
        response = client.post(
            "/api/report",
            json={"paper_ids": ["id1"]},
        )
        assert response.status_code == 422

    def test_report_papers_not_found(
        self,
        client: "TestClient",
    ):
        """Test that 404 is returned when papers not found."""
        with patch("research_agent.api.routes.get_vector_store") as mock_get:
            mock_store = MagicMock()
            mock_store.get_metadata.return_value = None
            mock_get.return_value = mock_store
            response = client.post(
                "/api/report",
                json={"query": "test", "paper_ids": ["nonexistent"]},
            )
            assert response.status_code == 404
