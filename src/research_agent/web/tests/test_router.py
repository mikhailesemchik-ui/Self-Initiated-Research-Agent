"""Tests for web router endpoints."""

import pytest
from fastapi.testclient import TestClient

from research_agent.main import app


@pytest.fixture
def client():
    """Create test client with session middleware."""
    return TestClient(app)


class TestPageRoutes:
    """Tests for page routes that return full HTML."""

    def test_index_redirects_to_search(self, client):
        """Test that index redirects to search page."""
        response = client.get("/", follow_redirects=False)
        assert response.status_code == 302
        assert response.headers["location"] == "/search"

    def test_search_page_returns_html(self, client):
        """Test search page returns HTML content."""
        response = client.get("/search")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Search for Papers" in response.text

    def test_rank_cluster_page_returns_html(self, client):
        """Test rank cluster page returns HTML content."""
        response = client.get("/rank-cluster")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Rank &amp; Cluster" in response.text or "Rank & Cluster" in response.text

    def test_clarify_page_returns_html(self, client):
        """Test clarify page returns HTML content."""
        response = client.get("/clarify")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Review" in response.text or "Clarify" in response.text

    def test_report_page_returns_html(self, client):
        """Test report page returns HTML content."""
        response = client.get("/report")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Report" in response.text

    def test_about_page_returns_html(self, client):
        """Test about page returns HTML content."""
        response = client.get("/about")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "About" in response.text

    def test_navigation_links_present(self, client):
        """Test that navigation links are present on pages."""
        response = client.get("/search")
        assert "/search" in response.text
        assert "/rank-cluster" in response.text
        assert "/clarify" in response.text
        assert "/report" in response.text
        assert "/about" in response.text


class TestRelevanceGatingUI:
    """Tests for relevance gating UI controls."""

    def test_rank_page_has_relevance_controls(self, client):
        """Test that rank page includes relevance gating controls."""
        response = client.get("/rank-cluster")
        assert response.status_code == 200

        # Check for threshold controls
        assert "enable_relevance_gate" in response.text
        assert "relevance_hard_threshold" in response.text
        assert "relevance_soft_threshold" in response.text
        assert "Advanced: Relevance Gating" in response.text

    def test_rank_page_has_threshold_sliders(self, client):
        """Test that rank page has threshold slider inputs."""
        response = client.get("/rank-cluster")
        assert response.status_code == 200

        # Check for slider input elements
        assert 'name="relevance_hard_threshold"' in response.text
        assert 'name="relevance_soft_threshold"' in response.text
        assert 'type="range"' in response.text

    def test_rank_page_default_thresholds(self, client):
        """Test that default threshold values are displayed."""
        response = client.get("/rank-cluster")
        assert response.status_code == 200

        # Default values: hard=0.25 (25%), soft=0.45 (45%)
        assert "25%" in response.text
        assert "45%" in response.text


class TestStaticFiles:
    """Tests for static file serving."""

    def test_css_file_served(self, client):
        """Test that CSS file is served."""
        response = client.get("/static/css/custom.css")
        assert response.status_code == 200
        assert "text/css" in response.headers["content-type"]

    def test_js_file_served(self, client):
        """Test that HTMX JS file is served."""
        response = client.get("/static/js/htmx.min.js")
        assert response.status_code == 200
