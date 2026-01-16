"""Tests for request and response models."""

import pytest
from pydantic import ValidationError

from research_agent.models.cluster import TopicCluster
from research_agent.models.paper import Paper, ScoredPaper
from research_agent.models.requests import (
    ClusterRequest,
    ClusterResponse,
    RankingWeights,
    RankResponse,
    SearchRequest,
    SearchResponse,
)


class TestSearchRequest:
    """Tests for SearchRequest model."""

    def test_valid_search_request(self):
        """Test creating a valid search request."""
        request = SearchRequest(query="machine learning", years=[2020, 2024], limit=50)
        assert request.query == "machine learning"
        assert request.years == [2020, 2024]
        assert request.limit == 50

    def test_empty_query_fails(self):
        """Test that empty query raises validation error."""
        with pytest.raises(ValidationError) as exc_info:
            SearchRequest(query="")
        assert "string_too_short" in str(exc_info.value).lower()

    def test_invalid_year_range_fails(self):
        """Test that from_year > to_year raises validation error."""
        with pytest.raises(ValidationError) as exc_info:
            SearchRequest(query="test", years=[2024, 2020])
        assert "from_year must be <= to_year" in str(exc_info.value)


class TestRankingWeights:
    """Tests for RankingWeights model."""

    def test_valid_weights(self):
        """Test creating valid ranking weights."""
        weights = RankingWeights(rel=0.5, recency=0.3, cite=0.2)
        assert weights.rel == 0.5
        assert weights.recency == 0.3
        assert weights.cite == 0.2

    def test_weights_must_sum_to_one(self):
        """Test that weights must sum to 1.0."""
        with pytest.raises(ValidationError) as exc_info:
            RankingWeights(rel=0.5, recency=0.5, cite=0.5)
        assert "sum to 1.0" in str(exc_info.value)

    def test_default_weights(self):
        """Test default weights sum to 1.0."""
        weights = RankingWeights()
        total = weights.rel + weights.recency + weights.cite
        assert abs(total - 1.0) < 1e-6


class TestSearchResponse:
    """Tests for SearchResponse model with proper typing."""

    @pytest.fixture
    def sample_paper(self) -> Paper:
        """Create a sample paper."""
        return Paper(
            paper_id="arxiv:2401.00001",
            title="Test Paper",
            abstract="Test abstract for the paper",
            year=2024,
            url="https://example.com/paper",
            citations=0,
            source="arxiv",
        )

    def test_papers_accepts_paper_objects(self, sample_paper):
        """Test that papers field accepts Paper objects."""
        response = SearchResponse(
            papers=[sample_paper],
            count=1,
            query="test query",
            sources=["arxiv"],
        )
        assert len(response.papers) == 1
        assert isinstance(response.papers[0], Paper)
        assert response.papers[0].title == "Test Paper"

    def test_query_is_required(self, sample_paper):
        """Test that query field is required."""
        with pytest.raises(ValidationError) as exc_info:
            SearchResponse(papers=[sample_paper], count=1)
        assert "query" in str(exc_info.value).lower()

    def test_serialization_preserves_paper_structure(self, sample_paper):
        """Test that serialization preserves Paper structure."""
        response = SearchResponse(
            papers=[sample_paper],
            count=1,
            query="test query",
        )
        data = response.model_dump()
        assert "papers" in data
        assert data["papers"][0]["paper_id"] == "arxiv:2401.00001"
        assert data["papers"][0]["title"] == "Test Paper"


class TestRankResponse:
    """Tests for RankResponse model with proper typing."""

    @pytest.fixture
    def sample_scored_paper(self) -> ScoredPaper:
        """Create a sample scored paper."""
        return ScoredPaper(
            paper_id="arxiv:2401.00001",
            title="Test Paper",
            abstract="Test abstract for the paper",
            year=2024,
            url="https://example.com/paper",
            citations=0,
            source="arxiv",
            query="test query",
            rel_score=0.9,
            recency_score=0.8,
            cite_score=0.7,
            total_score=0.85,
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        )

    def test_scored_papers_accepts_scored_paper_objects(self, sample_scored_paper):
        """Test that scored_papers field accepts ScoredPaper objects."""
        response = RankResponse(
            scored_papers=[sample_scored_paper],
            count=1,
        )
        assert len(response.scored_papers) == 1
        assert isinstance(response.scored_papers[0], ScoredPaper)
        assert response.scored_papers[0].total_score == 0.85

    def test_weights_used_optional(self, sample_scored_paper):
        """Test that weights_used is optional."""
        response = RankResponse(
            scored_papers=[sample_scored_paper],
            count=1,
            weights_used={"rel": 0.6, "recency": 0.2, "cite": 0.2},
        )
        assert response.weights_used == {"rel": 0.6, "recency": 0.2, "cite": 0.2}


class TestClusterResponse:
    """Tests for ClusterResponse model with proper typing."""

    @pytest.fixture
    def sample_cluster(self) -> TopicCluster:
        """Create a sample topic cluster."""
        return TopicCluster(
            cluster_id="cluster-1",
            label="Machine Learning Methods",
            paper_ids=["paper-1", "paper-2", "paper-3"],
            query="machine learning",
        )

    def test_clusters_accepts_topic_cluster_objects(self, sample_cluster):
        """Test that clusters field accepts TopicCluster objects."""
        response = ClusterResponse(
            clusters=[sample_cluster],
            count=1,
        )
        assert len(response.clusters) == 1
        assert isinstance(response.clusters[0], TopicCluster)
        assert response.clusters[0].label == "Machine Learning Methods"

    def test_method_has_default(self, sample_cluster):
        """Test that method has a default value."""
        response = ClusterResponse(
            clusters=[sample_cluster],
            count=1,
        )
        assert response.method == "kmeans"


class TestClusterRequest:
    """Tests for ClusterRequest model."""

    def test_valid_cluster_request(self):
        """Test creating a valid cluster request."""
        request = ClusterRequest(
            paper_ids=["p1", "p2", "p3"],
            query="machine learning",
            n=3,
        )
        assert len(request.paper_ids) == 3
        assert request.query == "machine learning"
        assert request.n == 3

    def test_min_papers_required(self):
        """Test that at least 3 papers are required."""
        with pytest.raises(ValidationError):
            ClusterRequest(paper_ids=["p1", "p2"], query="test")

    def test_query_is_required(self):
        """Test that query is required."""
        with pytest.raises(ValidationError) as exc_info:
            ClusterRequest(paper_ids=["p1", "p2", "p3"])
        assert "query" in str(exc_info.value).lower()
