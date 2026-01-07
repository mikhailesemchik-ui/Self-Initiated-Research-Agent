"""Tests for citation verification."""

import pytest

from ..paper_cards import create_paper_cards
from ..verifier import (
    extract_citations_from_text,
    get_citation_coverage,
    verify_citations,
    verify_synthesis_citations,
)


class TestExtractCitationsFromText:
    """Tests for citation extraction from text."""

    def test_extracts_markdown_citation_with_url(self):
        """Test extracting citation with URL."""
        text = "As shown in [arxiv:2401.1234](https://arxiv.org/abs/2401.1234)."
        citations = extract_citations_from_text(text)

        assert "arxiv:2401.1234" in citations

    def test_extracts_citation_without_url(self):
        """Test extracting citation without URL."""
        text = "As shown in [arxiv:2401.1234]."
        citations = extract_citations_from_text(text)

        assert "arxiv:2401.1234" in citations

    def test_extracts_multiple_citations(self):
        """Test extracting multiple citations."""
        text = "See [arxiv:2401.1](url) and [s2:abc123](url) for details."
        citations = extract_citations_from_text(text)

        assert "arxiv:2401.1" in citations
        assert "s2:abc123" in citations
        assert len(citations) == 2

    def test_ignores_non_paper_links(self):
        """Test that non-paper links are ignored."""
        text = "[Click here](https://example.com) for more info."
        citations = extract_citations_from_text(text)

        assert len(citations) == 0

    def test_handles_various_paper_id_formats(self):
        """Test handling various paper ID formats."""
        text = "[arxiv:2024.001](url) [s2:abc_123](url) [doi:10.1234](url)"
        citations = extract_citations_from_text(text)

        assert "arxiv:2024.001" in citations
        assert "s2:abc_123" in citations
        assert "doi:10.1234" in citations

    def test_empty_text_returns_empty_set(self):
        """Test that empty text returns empty set."""
        citations = extract_citations_from_text("")
        assert citations == set()


class TestVerifyCitations:
    """Tests for citation verification."""

    def test_all_valid_citations(self):
        """Test verification when all citations are valid."""
        text = "See [arxiv:2024.001](url) and [s2:abc123](url)."
        valid_ids = {"arxiv:2024.001", "s2:abc123", "arxiv:2020.050"}

        result = verify_citations(text, valid_ids)

        assert result.is_valid is True
        assert result.valid_citations == {"arxiv:2024.001", "s2:abc123"}
        assert result.invalid_citations == set()

    def test_some_invalid_citations(self):
        """Test verification with invalid citations."""
        text = "See [arxiv:2024.001](url) and [fake:999](url)."
        valid_ids = {"arxiv:2024.001", "s2:abc123"}

        result = verify_citations(text, valid_ids)

        assert result.is_valid is False
        assert result.valid_citations == {"arxiv:2024.001"}
        assert result.invalid_citations == {"fake:999"}

    def test_fixed_text_removes_invalid(self):
        """Test that fixed text removes invalid citations."""
        text = "See [arxiv:2024.001](url) and [fake:999](url) for details."
        valid_ids = {"arxiv:2024.001"}

        result = verify_citations(text, valid_ids)

        assert "[fake:999]" not in result.fixed_text
        assert "[arxiv:2024.001]" in result.fixed_text

    def test_all_invalid_citations(self):
        """Test verification when all citations are invalid."""
        text = "See [fake:1](url) and [fake:2](url)."
        valid_ids = {"arxiv:2024.001"}

        result = verify_citations(text, valid_ids)

        assert result.is_valid is False
        assert result.valid_citations == set()
        assert len(result.invalid_citations) == 2

    def test_no_citations_in_text(self):
        """Test verification when text has no citations."""
        text = "This is a plain text without any citations."
        valid_ids = {"arxiv:2024.001"}

        result = verify_citations(text, valid_ids)

        assert result.is_valid is True
        assert result.valid_citations == set()
        assert result.invalid_citations == set()


class TestVerifySynthesisCitations:
    """Tests for synthesis citation verification."""

    def test_verifies_against_paper_cards(self, sample_scored_papers):
        """Test verification using paper cards."""
        cards = create_paper_cards(sample_scored_papers)

        synthesis = "See [arxiv:2024.001](url) for deep learning."
        result = verify_synthesis_citations(synthesis, cards)

        assert result.is_valid is True
        assert "arxiv:2024.001" in result.valid_citations

    def test_detects_invalid_paper_reference(self, sample_scored_papers):
        """Test detection of invalid paper reference."""
        cards = create_paper_cards(sample_scored_papers)

        synthesis = "See [arxiv:fake.999](url) for details."
        result = verify_synthesis_citations(synthesis, cards)

        assert result.is_valid is False
        assert "arxiv:fake.999" in result.invalid_citations


class TestGetCitationCoverage:
    """Tests for citation coverage calculation."""

    def test_full_coverage(self, sample_scored_papers):
        """Test when all papers are cited."""
        cards = create_paper_cards(sample_scored_papers)

        # Cite all papers
        text = " ".join(f"[{c.paper_id}](url)" for c in cards)
        coverage, cited, total = get_citation_coverage(text, cards)

        assert coverage == 1.0
        assert cited == total
        assert total == len(sample_scored_papers)

    def test_partial_coverage(self, sample_scored_papers):
        """Test when some papers are cited."""
        cards = create_paper_cards(sample_scored_papers)

        # Cite only first two papers
        text = "[arxiv:2024.001](url) [s2:abc123](url)"
        coverage, cited, total = get_citation_coverage(text, cards)

        assert coverage == 0.5  # 2 out of 4
        assert cited == 2
        assert total == 4

    def test_zero_coverage(self, sample_scored_papers):
        """Test when no papers are cited."""
        cards = create_paper_cards(sample_scored_papers)

        text = "No citations here."
        coverage, cited, total = get_citation_coverage(text, cards)

        assert coverage == 0.0
        assert cited == 0
        assert total == len(sample_scored_papers)

    def test_empty_cards_returns_zero(self):
        """Test that empty cards list returns zero coverage."""
        text = "[arxiv:2024.001](url)"
        coverage, cited, total = get_citation_coverage(text, [])

        assert coverage == 0.0
        assert cited == 0
        assert total == 0
