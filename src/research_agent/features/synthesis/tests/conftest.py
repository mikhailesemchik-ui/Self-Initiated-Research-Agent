"""Pytest fixtures for synthesis tests."""

import pytest

from ....models.cluster import TopicCluster
from ....models.paper import ScoredPaper


@pytest.fixture
def sample_scored_papers():
    """Provide sample scored papers for testing."""
    return [
        ScoredPaper(
            paper_id="arxiv:2024.001",
            title="Deep Learning for Image Classification",
            abstract="This paper presents a novel deep learning approach using transformer architectures for image classification. We achieve state-of-the-art results on ImageNet.",
            year=2024,
            url="https://arxiv.org/abs/2024.001",
            citations=50,
            source="arxiv",
            query="machine learning",
            rel_score=0.95,
            recency_score=0.96,
            cite_score=0.45,
            total_score=0.85,
        ),
        ScoredPaper(
            paper_id="s2:abc123",
            title="Machine Learning in Healthcare Diagnosis",
            abstract="We explore machine learning techniques for medical diagnosis. Our supervised learning approach improves accuracy by 15%.",
            year=2023,
            url="https://semanticscholar.org/abc123",
            citations=120,
            source="s2",
            query="machine learning",
            rel_score=0.88,
            recency_score=0.92,
            cite_score=0.62,
            total_score=0.82,
        ),
        ScoredPaper(
            paper_id="arxiv:2020.050",
            title="Neural Networks for NLP Tasks",
            abstract="This study investigates LSTM and attention mechanisms for natural language processing tasks including classification and generation.",
            year=2020,
            url="https://arxiv.org/abs/2020.050",
            citations=500,
            source="arxiv",
            query="machine learning",
            rel_score=0.75,
            recency_score=0.64,
            cite_score=0.90,
            total_score=0.76,
        ),
        ScoredPaper(
            paper_id="arxiv:2024.100",
            title="Recent Advances in Reinforcement Learning",
            abstract="We present new reinforcement learning algorithms for robotics applications. Our approach shows improved sample efficiency.",
            year=2024,
            url="https://arxiv.org/abs/2024.100",
            citations=0,
            source="arxiv",
            query="machine learning",
            rel_score=0.70,
            recency_score=0.96,
            cite_score=0.0,
            total_score=0.68,
        ),
    ]


@pytest.fixture
def sample_clusters():
    """Provide sample clusters for testing."""
    return [
        TopicCluster(
            label="Deep Learning Methods",
            paper_ids=["arxiv:2024.001", "arxiv:2020.050"],
            query="machine learning",
        ),
        TopicCluster(
            label="Healthcare Applications",
            paper_ids=["s2:abc123"],
            query="machine learning",
        ),
        TopicCluster(
            label="Reinforcement Learning",
            paper_ids=["arxiv:2024.100"],
            query="machine learning",
        ),
    ]
