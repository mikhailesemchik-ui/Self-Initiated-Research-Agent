"""Pytest fixtures for ranking tests."""

import pytest

from ....models.paper import Paper


@pytest.fixture
def sample_papers():
    """Provide sample papers for testing."""
    return [
        Paper(
            paper_id="test:1",
            title="Recent Machine Learning Paper",
            abstract="This paper discusses modern deep learning techniques.",
            year=2024,
            url="https://example.com/1",
            citations=100,
            source="arxiv",
        ),
        Paper(
            paper_id="test:2",
            title="Older AI Research",
            abstract="This work explores classical artificial intelligence methods.",
            year=2010,
            url="https://example.com/2",
            citations=1000,
            source="s2",
        ),
        Paper(
            paper_id="test:3",
            title="Middle Ground Study",
            abstract="A balanced approach to machine learning and AI.",
            year=2018,
            url="https://example.com/3",
            citations=50,
            source="arxiv",
        ),
    ]


@pytest.fixture
def paper_no_year():
    """Paper without year information."""
    return Paper(
        paper_id="test:no_year",
        title="Paper Without Year",
        abstract="Abstract for paper with missing year.",
        year=None,
        url="https://example.com/no_year",
        citations=10,
        source="arxiv",
    )


@pytest.fixture
def paper_no_citations():
    """Paper without citation information."""
    return Paper(
        paper_id="test:no_cite",
        title="Paper Without Citations",
        abstract="Abstract for paper with missing citations.",
        year=2023,
        url="https://example.com/no_cite",
        citations=None,
        source="arxiv",
    )


@pytest.fixture
def paper_zero_citations():
    """Paper with zero citations."""
    return Paper(
        paper_id="test:zero_cite",
        title="Uncited Paper",
        abstract="Abstract for paper with zero citations.",
        year=2024,
        url="https://example.com/zero",
        citations=0,
        source="arxiv",
    )
