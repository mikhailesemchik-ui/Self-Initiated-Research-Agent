"""Tests for paper processing pipeline.

Tests P0-1 (year filter), P0-2 (pipeline order), P0-3 (deduplication).
"""

import pytest
from datetime import datetime

from ....models.paper import Paper
from ..pipeline import (
    normalize_title,
    titles_are_similar,
    extract_doi,
    deduplicate_papers,
    filter_papers_by_year,
    process_paper_pipeline,
)


# Fixtures
@pytest.fixture
def sample_arxiv_paper():
    """Create a sample arXiv paper."""
    return Paper(
        paper_id="arxiv:2401.12345",
        title="Deep Learning for Natural Language Processing",
        abstract="We present a novel approach to NLP using deep learning.",
        year=2024,
        url="https://arxiv.org/abs/2401.12345",
        citations=None,  # arXiv doesn't have citations
        source="arxiv",
    )


@pytest.fixture
def sample_s2_paper():
    """Create a sample Semantic Scholar paper."""
    return Paper(
        paper_id="s2:abc123def456",
        title="Deep Learning for Natural Language Processing",
        abstract="We present a novel approach to NLP using deep learning.",
        year=2024,
        url="https://semanticscholar.org/paper/abc123def456",
        citations=150,
        source="s2",
    )


@pytest.fixture
def papers_with_duplicates():
    """Create a list of papers with duplicates."""
    return [
        Paper(
            paper_id="arxiv:2401.001",
            title="Machine Learning Survey",
            abstract="A survey of ML.",
            year=2024,
            source="arxiv",
        ),
        Paper(
            paper_id="s2:ml_survey_1",
            title="Machine Learning Survey",  # Same title
            abstract="A survey of ML.",
            year=2024,
            citations=100,
            source="s2",
        ),
        Paper(
            paper_id="arxiv:2401.002",
            title="Deep Learning Advances",
            abstract="Recent advances in DL.",
            year=2023,
            source="arxiv",
        ),
        Paper(
            paper_id="s2:dl_advances_1",
            title="Deep Learning Advances",  # Same title
            abstract="Recent advances in DL.",
            year=2023,
            citations=200,
            source="s2",
        ),
        Paper(
            paper_id="arxiv:2401.003",
            title="Unique Paper",
            abstract="A unique paper.",
            year=2024,
            source="arxiv",
        ),
    ]


@pytest.fixture
def papers_mixed_years():
    """Create papers with mixed years for filtering tests."""
    return [
        Paper(
            paper_id="p1",
            title="Paper 2020",
            abstract="From 2020.",
            year=2020,
            source="arxiv",
        ),
        Paper(
            paper_id="p2",
            title="Paper 2021",
            abstract="From 2021.",
            year=2021,
            source="arxiv",
        ),
        Paper(
            paper_id="p3",
            title="Paper 2022",
            abstract="From 2022.",
            year=2022,
            source="s2",
            citations=50,
        ),
        Paper(
            paper_id="p4",
            title="Paper 2023",
            abstract="From 2023.",
            year=2023,
            source="s2",
            citations=100,
        ),
        Paper(
            paper_id="p5",
            title="Paper 2024",
            abstract="From 2024.",
            year=2024,
            source="arxiv",
        ),
        Paper(
            paper_id="p6",
            title="Paper No Year",
            abstract="No year.",
            year=None,
            source="arxiv",
        ),
    ]


class TestNormalizeTitle:
    """Tests for title normalization."""

    def test_lowercase_conversion(self):
        """Test that titles are converted to lowercase."""
        assert normalize_title("Deep Learning") == "deep learning"

    def test_special_chars_removed(self):
        """Test that special characters are removed."""
        assert normalize_title("Deep Learning: A Survey!") == "deep learning a survey"

    def test_extra_whitespace_removed(self):
        """Test that extra whitespace is normalized."""
        assert normalize_title("Deep   Learning  Survey") == "deep learning survey"

    def test_mixed_normalization(self):
        """Test combined normalization."""
        assert normalize_title("  Deep Learning: A (2024) Survey!  ") == "deep learning a 2024 survey"


class TestTitlesAreSimilar:
    """Tests for fuzzy title matching."""

    def test_identical_titles(self):
        """Test that identical titles are similar."""
        assert titles_are_similar("Deep Learning", "Deep Learning")

    def test_case_insensitive(self):
        """Test case-insensitive matching."""
        assert titles_are_similar("Deep Learning", "deep learning")

    def test_different_titles(self):
        """Test that different titles are not similar."""
        assert not titles_are_similar("Deep Learning", "Machine Learning")

    def test_minor_differences(self):
        """Test titles with minor differences are similar."""
        assert titles_are_similar(
            "Deep Learning for NLP",
            "Deep Learning for NLP.",
        )

    def test_threshold_boundary(self):
        """Test custom threshold."""
        # Lower threshold should match more
        assert titles_are_similar(
            "Deep Learning Survey",
            "Deep Learning Review",
            threshold=0.7,
        )
        # Higher threshold should be more strict
        assert not titles_are_similar(
            "Deep Learning Survey",
            "Deep Learning Review",
            threshold=0.95,
        )


class TestExtractDoi:
    """Tests for DOI extraction."""

    def test_doi_in_paper_id(self):
        """Test DOI extraction from paper_id."""
        paper = Paper(
            paper_id="10.1234/example.2024",
            title="Test",
            abstract="Test",
            source="s2",
        )
        assert extract_doi(paper) == "10.1234/example.2024"

    def test_doi_in_url(self):
        """Test DOI extraction from URL."""
        paper = Paper(
            paper_id="arxiv:2401.001",
            title="Test",
            abstract="Test",
            url="https://doi.org/10.1234/example.2024",
            source="arxiv",
        )
        assert extract_doi(paper) == "10.1234/example.2024"

    def test_no_doi(self):
        """Test when no DOI is present."""
        paper = Paper(
            paper_id="arxiv:2401.001",
            title="Test",
            abstract="Test",
            url="https://arxiv.org/abs/2401.001",
            source="arxiv",
        )
        assert extract_doi(paper) is None


class TestDeduplicatePapers:
    """Tests for paper deduplication (P0-3)."""

    def test_empty_list(self):
        """Test deduplication of empty list."""
        assert deduplicate_papers([]) == []

    def test_no_duplicates(self):
        """Test list with no duplicates."""
        papers = [
            Paper(paper_id="p1", title="Paper 1", abstract="A1", year=2024, source="arxiv"),
            Paper(paper_id="p2", title="Paper 2", abstract="A2", year=2024, source="s2"),
        ]
        result = deduplicate_papers(papers)
        assert len(result) == 2

    def test_duplicate_by_title_same_year(self, papers_with_duplicates):
        """Test P0-3: Duplicate removal by fuzzy title matching."""
        result = deduplicate_papers(papers_with_duplicates)
        # Should have 3 unique papers (2 duplicates removed)
        assert len(result) == 3

    def test_s2_preferred_over_arxiv(self, papers_with_duplicates):
        """Test P0-3: S2 papers preferred over arXiv."""
        result = deduplicate_papers(papers_with_duplicates)
        # S2 versions should be kept (they have citations)
        sources = [p.source for p in result]
        # Two papers should be S2, one arXiv (the unique one)
        assert sources.count("s2") == 2
        assert sources.count("arxiv") == 1

    def test_different_years_not_duplicates(self):
        """Test that same title but different years are not duplicates."""
        papers = [
            Paper(paper_id="p1", title="Survey", abstract="A1", year=2023, source="arxiv"),
            Paper(paper_id="p2", title="Survey", abstract="A2", year=2024, source="arxiv"),
        ]
        result = deduplicate_papers(papers)
        assert len(result) == 2

    def test_doi_based_deduplication(self):
        """Test deduplication by DOI."""
        papers = [
            Paper(
                paper_id="10.1234/test",
                title="Paper A",
                abstract="A1",
                year=2024,
                source="s2",
            ),
            Paper(
                paper_id="arxiv:2401.001",
                title="Paper B",  # Different title
                abstract="A2",
                year=2024,
                url="https://doi.org/10.1234/test",  # Same DOI
                source="arxiv",
            ),
        ]
        result = deduplicate_papers(papers)
        # Should dedupe by DOI
        assert len(result) == 1


class TestFilterPapersByYear:
    """Tests for year filtering (P0-1)."""

    def test_no_filter(self, papers_mixed_years):
        """Test with no year filter applied."""
        result = filter_papers_by_year(papers_mixed_years)
        assert len(result) == 6  # All papers including None year

    def test_min_year_filter(self, papers_mixed_years):
        """Test P0-1: Minimum year filter."""
        result = filter_papers_by_year(papers_mixed_years, year_min=2023)
        years = [p.year for p in result if p.year]
        assert all(y >= 2023 for y in years)
        # Should have 2023 and 2024, not None
        assert len(result) == 2

    def test_max_year_filter(self, papers_mixed_years):
        """Test P0-1: Maximum year filter."""
        result = filter_papers_by_year(papers_mixed_years, year_max=2021)
        years = [p.year for p in result if p.year]
        assert all(y <= 2021 for y in years)
        assert len(result) == 2

    def test_year_range_filter(self, papers_mixed_years):
        """Test P0-1: Year range filter."""
        result = filter_papers_by_year(papers_mixed_years, year_min=2021, year_max=2023)
        years = [p.year for p in result]
        assert all(2021 <= y <= 2023 for y in years)
        assert len(result) == 3

    def test_missing_year_excluded(self, papers_mixed_years):
        """Test P0-1: Papers with missing year excluded when filter applied."""
        result = filter_papers_by_year(papers_mixed_years, year_min=2020)
        # Paper with None year should be excluded
        assert all(p.year is not None for p in result)


class TestProcessPaperPipeline:
    """Tests for complete processing pipeline (P0-2)."""

    def test_pipeline_order(self, papers_with_duplicates):
        """Test P0-2: Pipeline executes in correct order (dedup -> filter -> limit)."""
        # 5 papers with 2 duplicates = 3 unique
        result = process_paper_pipeline(papers_with_duplicates, year_min=2024, limit=10)
        # Should dedupe first (3 unique), then filter (2 in 2024), then limit
        assert len(result) == 2

    def test_limit_applied_last(self, papers_mixed_years):
        """Test P0-2: Limit applied after filtering."""
        result = process_paper_pipeline(papers_mixed_years, year_min=2020, year_max=2024, limit=2)
        # Should filter first (5 papers with year), then limit to 2
        assert len(result) == 2

    def test_limit_not_exceeded(self, papers_mixed_years):
        """Test that limit is respected."""
        result = process_paper_pipeline(papers_mixed_years, limit=3)
        assert len(result) <= 3

    def test_empty_after_filter(self, papers_mixed_years):
        """Test pipeline with filter that excludes all papers."""
        result = process_paper_pipeline(papers_mixed_years, year_min=2030)
        assert len(result) == 0

    def test_no_options(self, papers_mixed_years):
        """Test pipeline with no filters or limit."""
        result = process_paper_pipeline(papers_mixed_years)
        # Should still dedupe
        assert len(result) == 6
