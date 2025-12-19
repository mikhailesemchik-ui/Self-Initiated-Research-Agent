"""Pytest fixtures for clustering tests."""

import numpy as np
import pytest


@pytest.fixture
def sample_embeddings():
    """Provide sample embeddings for testing."""
    # Create 10 embeddings with 384 dimensions
    # Make them clusterable (3 clusters of similar embeddings)
    np.random.seed(42)

    # Cluster 1: ML papers (embeddings around [1, 0, 0, ...])
    cluster1 = np.random.randn(3, 384) * 0.1
    cluster1[:, 0] += 1.0

    # Cluster 2: Physics papers (embeddings around [0, 1, 0, ...])
    cluster2 = np.random.randn(4, 384) * 0.1
    cluster2[:, 1] += 1.0

    # Cluster 3: Biology papers (embeddings around [0, 0, 1, ...])
    cluster3 = np.random.randn(3, 384) * 0.1
    cluster3[:, 2] += 1.0

    # Combine
    embeddings = np.vstack([cluster1, cluster2, cluster3])

    return embeddings


@pytest.fixture
def sample_paper_metadata():
    """Provide sample paper metadata for labeling."""
    return [
        {
            "title": "Deep Learning for Image Classification",
            "abstract": "This paper discusses deep learning methods for image classification using convolutional neural networks.",
        },
        {
            "title": "Machine Learning in Healthcare",
            "abstract": "We explore machine learning applications in healthcare diagnosis and prediction.",
        },
        {
            "title": "Neural Networks for Natural Language Processing",
            "abstract": "This study presents neural network architectures for natural language processing tasks.",
        },
    ]
