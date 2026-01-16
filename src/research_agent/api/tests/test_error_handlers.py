"""Tests for API error handlers."""

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


class TestValidationErrorHandler:
    """Tests for 422 validation error handler."""

    def test_validation_error_format(self, client: "TestClient"):
        """Test that validation errors return proper format."""
        response = client.post(
            "/api/search",
            json={"query": "", "limit": 50},
        )
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data
        assert "errors" in data
        assert isinstance(data["errors"], list)

    def test_validation_error_contains_field_info(self, client: "TestClient"):
        """Test that validation errors contain field information."""
        response = client.post(
            "/api/search",
            json={"query": "test", "limit": -1},
        )
        assert response.status_code == 422
        data = response.json()
        errors = data["errors"]
        assert len(errors) > 0
        error = errors[0]
        assert "loc" in error
        assert "msg" in error

    def test_validation_error_missing_required_field(self, client: "TestClient"):
        """Test validation error for missing required field."""
        response = client.post(
            "/api/search",
            json={"limit": 50},
        )
        assert response.status_code == 422
        data = response.json()
        errors = data["errors"]
        field_names = [e["loc"][-1] for e in errors]
        assert "query" in field_names


class TestNotFoundHandler:
    """Tests for 404 not found responses."""

    def test_404_endpoint_not_found(self, client: "TestClient"):
        """Test that non-existent endpoint returns 404."""
        response = client.get("/api/nonexistent")
        assert response.status_code == 404

    def test_404_with_detail(
        self,
        client: "TestClient",
    ):
        """Test that 404 response contains detail."""
        with patch("research_agent.api.routes.get_arxiv_client") as mock_arxiv:
            with patch("research_agent.api.routes.get_s2_client") as mock_s2:
                with patch("research_agent.api.routes.get_vector_store"):
                    mock_arxiv.return_value.search = AsyncMock(return_value=[])
                    mock_s2.return_value.search = AsyncMock(return_value=[])
                    response = client.post(
                        "/api/search",
                        json={"query": "nonexistent"},
                    )
                    assert response.status_code == 404
                    data = response.json()
                    assert "detail" in data


class TestInternalServerErrorHandler:
    """Tests for 500 internal server error handler."""

    def test_500_error_on_clusterer_runtime_error(
        self,
        client: "TestClient",
    ):
        """Test that RuntimeError in clusterer returns 500."""
        with patch("research_agent.api.routes.get_clusterer") as mock_clusterer:
            mock_clusterer.return_value.cluster_papers.side_effect = RuntimeError(
                "Clustering failed unexpectedly"
            )
            response = client.post(
                "/api/cluster",
                json={
                    "paper_ids": ["id1", "id2", "id3"],
                    "query": "test",
                },
            )
            assert response.status_code == 500
            data = response.json()
            assert "detail" in data


class TestBadRequestHandler:
    """Tests for 400 bad request handler."""

    def test_400_on_invalid_json(self, client: "TestClient"):
        """Test that invalid JSON returns 422."""
        response = client.post(
            "/api/search",
            content="not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422

    def test_400_on_clusterer_value_error(
        self,
        client: "TestClient",
    ):
        """Test that clusterer ValueError returns 400."""
        with patch("research_agent.api.routes.get_clusterer") as mock_clusterer:
            mock_clusterer.return_value.cluster_papers.side_effect = ValueError(
                "Not enough papers to cluster"
            )
            response = client.post(
                "/api/cluster",
                json={
                    "paper_ids": ["id1", "id2", "id3"],
                    "query": "test",
                },
            )
            assert response.status_code == 400
            data = response.json()
            assert "Not enough papers" in data["detail"]
