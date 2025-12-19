"""
Comprehensive tests for query refinement based on user answers.

Tests verify that queries and filters are correctly refined.
"""

import pytest

from ..refiner import refine_query


class TestRefineQuery:
    """Test query refinement logic."""

    def test_refine_query_no_answers(self):
        """Test refinement with no answers returns original query."""
        refined = refine_query("machine learning", {})

        assert refined["query"] == "machine learning"
        assert len(refined) == 1  # Only query field

    def test_refine_query_year_range(self):
        """Test year range refinement."""
        answers = {"year_range": "Recent only (2022-2024)"}
        refined = refine_query("machine learning", answers)

        assert refined["year_min"] == 2022
        assert refined["year_max"] == 2024

    def test_refine_query_year_range_last_5_years(self):
        """Test year range refinement for last 5 years."""
        answers = {"year_range": "Last 5 years (2019-2024)"}
        refined = refine_query("machine learning", answers)

        assert refined["year_min"] == 2019
        assert refined["year_max"] == 2024

    def test_refine_query_all_years(self):
        """Test that all years option doesn't add year filter."""
        answers = {"year_range": "All years"}
        refined = refine_query("machine learning", answers)

        assert "year_min" not in refined
        assert "year_max" not in refined

    def test_refine_query_topic_focus(self):
        """Test topic focus refinement."""
        answers = {"topic_focus": "Deep Learning"}
        refined = refine_query("machine learning", answers)

        assert "Deep Learning" in refined["query"]
        assert refined["topic_filter"] == "Deep Learning"

    def test_refine_query_topic_all(self):
        """Test that all topics option doesn't modify query."""
        answers = {"topic_focus": "All topics equally"}
        refined = refine_query("machine learning", answers)

        assert refined["query"] == "machine learning"
        assert "topic_filter" not in refined

    def test_refine_query_citation_highly_cited(self):
        """Test highly-cited papers filter."""
        answers = {"citation_threshold": "Only highly-cited (100+ citations)"}
        refined = refine_query("machine learning", answers)

        assert refined["min_citations"] == 100

    def test_refine_query_citation_only_cited(self):
        """Test only cited papers filter."""
        answers = {"citation_threshold": "Only cited papers (avg: 50 citations)"}
        refined = refine_query("machine learning", answers)

        assert refined["min_citations"] == 1

    def test_refine_query_citation_include_all(self):
        """Test include all papers option."""
        answers = {"citation_threshold": "Include all papers"}
        refined = refine_query("machine learning", answers)

        assert "min_citations" not in refined

    def test_refine_query_methodology_empirical(self):
        """Test empirical methodology filter."""
        answers = {"methodology_type": "Empirical/Experimental"}
        refined = refine_query("machine learning", answers)

        assert "empirical" in refined["query"] or "experimental" in refined["query"]

    def test_refine_query_methodology_theoretical(self):
        """Test theoretical methodology filter."""
        answers = {"methodology_type": "Theoretical"}
        refined = refine_query("machine learning", answers)

        assert "theoretical" in refined["query"] or "theory" in refined["query"]

    def test_refine_query_methodology_survey(self):
        """Test survey methodology filter."""
        answers = {"methodology_type": "Survey/Review"}
        refined = refine_query("machine learning", answers)

        assert "survey" in refined["query"] or "review" in refined["query"]

    def test_refine_query_methodology_all_types(self):
        """Test all types option doesn't modify query."""
        answers = {"methodology_type": "All types"}
        refined = refine_query("machine learning", answers)

        # Should not add methodology keywords
        assert refined["query"] == "machine learning"

    def test_refine_query_source_arxiv_only(self):
        """Test arXiv-only source filter."""
        answers = {"source_preference": "arXiv preprints (faster, cutting-edge)"}
        refined = refine_query("machine learning", answers)

        assert refined["sources"] == ["arxiv"]

    def test_refine_query_source_s2_only(self):
        """Test S2-only source filter."""
        answers = {"source_preference": "Semantic Scholar (peer-reviewed focus)"}
        refined = refine_query("machine learning", answers)

        assert refined["sources"] == ["s2"]

    def test_refine_query_source_both(self):
        """Test both sources option."""
        answers = {"source_preference": "Both sources"}
        refined = refine_query("machine learning", answers)

        assert "sources" not in refined

    def test_refine_query_multiple_answers(self):
        """Test refinement with multiple answers."""
        answers = {
            "year_range": "Recent only (2022-2024)",
            "topic_focus": "Deep Learning",
            "citation_threshold": "Only highly-cited (100+ citations)",
            "source_preference": "arXiv preprints (faster, cutting-edge)",
        }
        refined = refine_query("machine learning", answers)

        assert refined["year_min"] == 2022
        assert refined["year_max"] == 2024
        assert "Deep Learning" in refined["query"]
        assert refined["min_citations"] == 100
        assert refined["sources"] == ["arxiv"]

    def test_refine_query_preserves_original(self):
        """Test that original query is included in refined query."""
        answers = {"topic_focus": "Neural Networks"}
        refined = refine_query("machine learning", answers)

        assert "machine learning" in refined["query"]
        assert "Neural Networks" in refined["query"]

    def test_refine_query_cumulative_modifications(self):
        """Test that query modifications are cumulative."""
        answers = {
            "topic_focus": "Deep Learning",
            "methodology_type": "Empirical/Experimental",
        }
        refined = refine_query("machine learning", answers)

        # Should contain original + topic + methodology
        assert "machine learning" in refined["query"]
        assert "Deep Learning" in refined["query"]
        assert "empirical" in refined["query"] or "experimental" in refined["query"]
