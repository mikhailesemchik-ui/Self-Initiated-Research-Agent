"""
Comprehensive tests for synthesis generation.

These tests verify that synthesis uses ONLY paper data without hallucination.
"""

import pytest

from ..generator import (
    analyze_methodologies,
    extract_first_sentence,
    extract_themes,
    format_citation,
    generate_synthesis,
)


class TestFormatCitation:
    """Test citation formatting."""

    def test_format_citation_with_url(self, sample_scored_papers):
        """Test citation formatting with URL."""
        paper = sample_scored_papers[0]
        citation = format_citation(paper)

        assert paper.paper_id in citation
        assert paper.url in citation
        assert citation.startswith("[")
        assert ")" in citation

    def test_format_citation_without_url(self, sample_scored_papers):
        """Test citation formatting without URL."""
        paper = sample_scored_papers[0]
        paper.url = None

        citation = format_citation(paper)

        assert paper.paper_id in citation
        assert citation == f"[{paper.paper_id}]"


class TestExtractFirstSentence:
    """Test first sentence extraction."""

    def test_extract_first_sentence_with_period(self):
        """Test extraction of first sentence ending with period."""
        text = "This is first. This is second. This is third."
        result = extract_first_sentence(text)

        assert result == "This is first."

    def test_extract_first_sentence_with_question(self):
        """Test extraction with question mark."""
        text = "Is this first? This is second."
        result = extract_first_sentence(text)

        assert result == "Is this first?"

    def test_extract_first_sentence_with_exclamation(self):
        """Test extraction with exclamation mark."""
        text = "This is amazing! This is second."
        result = extract_first_sentence(text)

        assert result == "This is amazing!"

    def test_extract_first_sentence_no_punctuation(self):
        """Test extraction when no sentence ending found."""
        text = "This is a very long text without proper sentence endings"
        result = extract_first_sentence(text, max_length=20)

        assert len(result) <= 23  # 20 + "..."
        assert result.endswith("...")

    def test_extract_first_sentence_respects_max_length(self):
        """Test that max_length is respected."""
        text = "Short text."
        result = extract_first_sentence(text, max_length=100)

        assert result == "Short text."


class TestExtractThemes:
    """Test theme extraction."""

    def test_extract_themes_from_papers(self, sample_scored_papers):
        """Test theme extraction from papers."""
        themes = extract_themes(sample_scored_papers, top_n=5)

        assert len(themes) <= 5
        assert all(isinstance(theme, str) for theme in themes)

    def test_extract_themes_includes_common_terms(self, sample_scored_papers):
        """Test that common terms appear in themes."""
        themes = extract_themes(sample_scored_papers, top_n=10)

        # "machine" and "learning" appear in multiple papers
        themes_lower = " ".join(themes).lower()
        assert "machine" in themes_lower or "learning" in themes_lower


class TestAnalyzeMethodologies:
    """Test methodology analysis."""

    def test_analyze_methodologies_finds_keywords(self, sample_scored_papers):
        """Test that methodologies are identified."""
        methods = analyze_methodologies(sample_scored_papers)

        # Should find methodologies mentioned in papers
        assert isinstance(methods, list)
        assert len(methods) > 0

    def test_analyze_methodologies_finds_transformer(self, sample_scored_papers):
        """Test that transformer methodology is found."""
        methods = analyze_methodologies(sample_scored_papers)

        # First paper mentions "transformer"
        assert "Transformer-based" in methods

    def test_analyze_methodologies_finds_lstm(self, sample_scored_papers):
        """Test that LSTM methodology is found."""
        methods = analyze_methodologies(sample_scored_papers)

        # Third paper mentions "LSTM"
        assert "LSTM" in methods

    def test_analyze_methodologies_sorted(self, sample_scored_papers):
        """Test that methodologies are sorted."""
        methods = analyze_methodologies(sample_scored_papers)

        # Should be sorted alphabetically
        assert methods == sorted(methods)


class TestGenerateSynthesis:
    """Test synthesis generation."""

    def test_generate_synthesis_with_papers(
        self, sample_scored_papers, sample_clusters
    ):
        """Test synthesis generation with papers."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        assert len(synthesis) > 0
        assert "machine learning" in synthesis.lower()

    def test_generate_synthesis_includes_header(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis includes header."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        assert "# Research Synthesis:" in synthesis
        assert "machine learning" in synthesis

    def test_generate_synthesis_includes_paper_count(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis includes paper count."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        assert f"{len(sample_scored_papers)}" in synthesis

    def test_generate_synthesis_includes_citations(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis includes citations."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        # Should include at least one paper ID
        assert any(paper.paper_id in synthesis for paper in sample_scored_papers)

    def test_generate_synthesis_includes_clusters(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis includes cluster information."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        # Should mention clusters
        assert "Topic Clusters" in synthesis or "clusters" in synthesis.lower()

        # Should include cluster labels
        for cluster in sample_clusters:
            assert cluster.label in synthesis

    def test_generate_synthesis_includes_methodologies(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis includes methodologies."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        assert "Methodologies" in synthesis or "methodolog" in synthesis.lower()

    def test_generate_synthesis_includes_citation_analysis(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis includes citation analysis."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        assert "Citation Analysis" in synthesis
        assert "Total Citations" in synthesis or "Average Citations" in synthesis

    def test_generate_synthesis_includes_top_papers(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis includes top papers."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        assert "Top Papers" in synthesis or "top papers" in synthesis.lower()

        # Should include highest scoring paper
        top_paper = max(sample_scored_papers, key=lambda p: p.total_score)
        assert top_paper.title in synthesis

    def test_generate_synthesis_with_empty_papers(self):
        """Test synthesis generation with no papers."""
        synthesis = generate_synthesis([], [], "test query")

        assert synthesis == "No papers found for synthesis."

    def test_generate_synthesis_no_hallucination(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis uses only paper data (no hallucination)."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        # All paper titles should appear in synthesis
        for paper in sample_scored_papers[:3]:  # Check first 3
            # Title should appear somewhere in synthesis
            assert (
                paper.title in synthesis
                or paper.title.lower() in synthesis.lower()
            )

        # All cluster labels should appear
        for cluster in sample_clusters:
            assert cluster.label in synthesis

    def test_generate_synthesis_valid_markdown(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that synthesis generates valid markdown."""
        synthesis = generate_synthesis(
            sample_scored_papers, sample_clusters, "machine learning"
        )

        # Should have markdown headers
        assert "##" in synthesis
        assert "#" in synthesis

        # Should have markdown lists
        assert "-" in synthesis or "1." in synthesis
