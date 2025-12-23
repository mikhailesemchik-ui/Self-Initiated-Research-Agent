"""Tests for OpenAlex API client."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from research_agent.external.openalex_client import (
    OpenAlexClient,
    get_openalex_client,
)
from research_agent.models.paper import Paper


class TestOpenAlexClient:
    """Tests for OpenAlexClient class."""

    def test_init(self):
        """Test client initialization."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            assert client.base_url == "https://api.openalex.org/works"
            assert client._is_available is None

    def test_build_year_filter_both_years(self):
        """Test year filter with both from and to years."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            result = client._build_year_filter(2020, 2024)
            assert result == "publication_year:2020-2024"

    def test_build_year_filter_from_only(self):
        """Test year filter with from year only."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            result = client._build_year_filter(2020, None)
            assert result == "publication_year:>=2020"

    def test_build_year_filter_to_only(self):
        """Test year filter with to year only."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            result = client._build_year_filter(None, 2024)
            assert result == "publication_year:<=2024"

    def test_build_year_filter_none(self):
        """Test year filter with no years."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            result = client._build_year_filter(None, None)
            assert result is None


class TestAbstractReconstruction:
    """Tests for abstract reconstruction from inverted index."""

    def test_reconstruct_abstract_simple(self):
        """Test reconstructing a simple abstract."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            inverted_index = {
                "Machine": [0],
                "learning": [1],
                "is": [2],
                "great": [3],
            }

            result = client._reconstruct_abstract(inverted_index)
            assert result == "Machine learning is great"

    def test_reconstruct_abstract_with_repeated_words(self):
        """Test reconstructing abstract with repeated words."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            inverted_index = {
                "The": [0, 4],
                "quick": [1],
                "fox": [2, 5],
                "jumps": [3],
            }

            result = client._reconstruct_abstract(inverted_index)
            assert result == "The quick fox jumps The fox"

    def test_reconstruct_abstract_empty(self):
        """Test reconstructing empty abstract."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            result = client._reconstruct_abstract({})
            assert result == ""

    def test_reconstruct_abstract_none(self):
        """Test reconstructing None abstract."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            result = client._reconstruct_abstract(None)
            assert result == ""


class TestParsePaper:
    """Tests for parsing individual papers."""

    def test_parse_paper_complete(self):
        """Test parsing a complete paper."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            item = {
                "id": "https://openalex.org/W1234567890",
                "title": "Test Paper Title",
                "abstract_inverted_index": {"Test": [0], "abstract": [1]},
                "publication_year": 2024,
                "doi": "10.1234/test.2024",
                "cited_by_count": 42,
            }

            paper = client._parse_paper(item)

            assert paper is not None
            assert paper.paper_id == "openalex:W1234567890"
            assert paper.title == "Test Paper Title"
            assert paper.abstract == "Test abstract"
            assert paper.year == 2024
            assert paper.url == "https://doi.org/10.1234/test.2024"
            assert paper.citations == 42
            assert paper.source == "openalex"

    def test_parse_paper_without_doi(self):
        """Test parsing paper without DOI uses OpenAlex URL."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            item = {
                "id": "https://openalex.org/W1234567890",
                "title": "Test Paper",
                "abstract_inverted_index": {"Test": [0]},
                "publication_year": 2024,
                "doi": None,
                "cited_by_count": 10,
            }

            paper = client._parse_paper(item)

            assert paper is not None
            assert paper.url == "https://openalex.org/W1234567890"

    def test_parse_paper_missing_id(self):
        """Test parsing paper without ID returns None."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            item = {
                "title": "Test Paper",
                "abstract_inverted_index": {"Test": [0]},
            }

            paper = client._parse_paper(item)
            assert paper is None

    def test_parse_paper_missing_title(self):
        """Test parsing paper without title returns None."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            item = {
                "id": "https://openalex.org/W1234567890",
                "title": "",
                "abstract_inverted_index": {"Test": [0]},
            }

            paper = client._parse_paper(item)
            assert paper is None

    def test_parse_paper_missing_abstract(self):
        """Test parsing paper without abstract returns None."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            item = {
                "id": "https://openalex.org/W1234567890",
                "title": "Test Paper",
                "abstract_inverted_index": None,
            }

            paper = client._parse_paper(item)
            assert paper is None


class TestParseResponse:
    """Tests for parsing OpenAlex response."""

    def test_parse_response_with_results(self):
        """Test parsing response with results."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            data = {
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "title": "Paper 1",
                        "abstract_inverted_index": {"Abstract": [0], "one": [1]},
                        "publication_year": 2024,
                        "doi": "10.1/1",
                        "cited_by_count": 10,
                    },
                    {
                        "id": "https://openalex.org/W2",
                        "title": "Paper 2",
                        "abstract_inverted_index": {"Abstract": [0], "two": [1]},
                        "publication_year": 2023,
                        "doi": "10.1/2",
                        "cited_by_count": 20,
                    },
                ]
            }

            papers = client._parse_openalex_response(data)

            assert len(papers) == 2
            assert papers[0].paper_id == "openalex:W1"
            assert papers[1].paper_id == "openalex:W2"

    def test_parse_response_empty_results(self):
        """Test parsing response with no results."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            data = {"results": []}

            papers = client._parse_openalex_response(data)
            assert papers == []

    def test_parse_response_missing_results_key(self):
        """Test parsing response without results key."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            data = {"meta": {"count": 0}}

            papers = client._parse_openalex_response(data)
            assert papers == []


class TestStatusMessage:
    """Tests for status message generation."""

    def test_status_message_not_checked(self):
        """Test status message when not checked."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()

            assert client.get_status_message() == "Not checked"

    def test_status_message_available(self):
        """Test status message when available."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()
            client._is_available = True

            assert client.get_status_message() == "Available"

    def test_status_message_unavailable(self):
        """Test status message when unavailable."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = OpenAlexClient()
            client._is_available = False

            assert client.get_status_message() == "Unavailable"


class TestGetOpenAlexClient:
    """Tests for get_openalex_client function."""

    def test_get_openalex_client_returns_client(self):
        """Test that get_openalex_client returns a client instance."""
        with patch("research_agent.external.openalex_client.get_settings") as mock_settings:
            mock_settings.return_value.openalex_base = "https://api.openalex.org/works"
            client = get_openalex_client()

            assert isinstance(client, OpenAlexClient)
