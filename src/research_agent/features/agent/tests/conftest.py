"""Pytest fixtures for agent tests."""

import pytest

from ....models.cluster import TopicCluster
from ....models.paper import ScoredPaper


@pytest.fixture
def sample_papers_for_clarification():
    """Provide sample papers with varied characteristics for clarification."""
    return [
        ScoredPaper(
            paper_id="arxiv:2024.001",
            title="Deep Learning Methods",
            abstract="Empirical study of deep learning for image classification.",
            year=2024,
            citations=10,
            source="arxiv",
            query="test",
            rel_score=0.9,
            recency_score=0.96,
            cite_score=0.3,
            total_score=0.85,
        ),
        ScoredPaper(
            paper_id="s2:abc123",
            title="Theoretical Analysis",
            abstract="Theoretical foundations of machine learning theory.",
            year=2020,
            citations=500,
            source="s2",
            query="test",
            rel_score=0.8,
            recency_score=0.64,
            cite_score=0.9,
            total_score=0.78,
        ),
        ScoredPaper(
            paper_id="arxiv:2023.050",
            title="Survey Paper",
            abstract="Comprehensive survey of neural network methods.",
            year=2023,
            citations=0,
            source="arxiv",
            query="test",
            rel_score=0.7,
            recency_score=0.92,
            cite_score=0.0,
            total_score=0.70,
        ),
    ]


@pytest.fixture
def sample_clusters_for_clarification():
    """Provide sample clusters for clarification."""
    return [
        TopicCluster(
            label="Deep Learning",
            paper_ids=["arxiv:2024.001"],
            query="test",
        ),
        TopicCluster(
            label="Machine Learning Theory",
            paper_ids=["s2:abc123"],
            query="test",
        ),
        TopicCluster(
            label="Neural Networks",
            paper_ids=["arxiv:2023.050"],
            query="test",
        ),
    ]
