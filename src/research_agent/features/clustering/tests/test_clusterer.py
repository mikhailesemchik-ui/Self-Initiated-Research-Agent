"""
Comprehensive tests for paper clustering.

These tests are PRIORITY according to the implementation plan.
Focus on: optimal k selection, k-means execution, minimum papers requirement, cluster assignment.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from ..clusterer import PaperClusterer, auto_select_k


class TestAutoSelectK:
    """Test automatic k selection using silhouette score."""

    def test_auto_select_k_with_valid_embeddings(self, sample_embeddings):
        """Test auto k selection with valid embeddings."""
        k = auto_select_k(sample_embeddings, min_k=2, max_k=5)

        # Should select a k between min_k and max_k
        assert 2 <= k <= 5

    def test_auto_select_k_returns_best_silhouette(self, sample_embeddings):
        """Test that auto_select_k returns k with best silhouette score."""
        # With our sample embeddings (3 clear clusters), k=3 should be selected
        k = auto_select_k(sample_embeddings, min_k=2, max_k=5)

        # Should select 3 clusters (the true number)
        assert k == 3

    def test_auto_select_k_respects_sqrt_limit(self):
        """Test that max_k is limited to sqrt(n_samples)."""
        # Create 9 samples (sqrt = 3)
        embeddings = np.random.rand(9, 384)

        # Request max_k=10, but should be limited to sqrt(9) = 3
        k = auto_select_k(embeddings, min_k=2, max_k=10)

        # Should return k <= 3
        assert k <= 3

    def test_auto_select_k_with_few_samples_raises(self):
        """Test that auto_select_k raises error with too few samples."""
        embeddings = np.random.rand(1, 384)

        with pytest.raises(ValueError, match="Need at least 2 samples"):
            auto_select_k(embeddings, min_k=2, max_k=5)

    def test_auto_select_k_with_min_k_equals_n_samples(self):
        """Test edge case where min_k equals number of samples."""
        embeddings = np.random.rand(5, 384)

        # min_k=5, n_samples=5, max_k_limit should be 4 (n_samples - 1)
        k = auto_select_k(embeddings, min_k=2, max_k=10)

        # Should return min_k when max_k_limit < min_k
        assert 2 <= k <= 4

    def test_auto_select_k_with_two_samples(self):
        """Test auto_select_k with exactly 2 samples."""
        embeddings = np.random.rand(2, 384)

        k = auto_select_k(embeddings, min_k=2, max_k=5)

        # With 2 samples, can only have k=2
        assert k == 2


class TestPaperClusterer:
    """Test PaperClusterer class."""

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_papers_with_auto_k(self, mock_get_vector_store, sample_embeddings):
        """Test clustering with automatic k selection."""
        # Mock vector store
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        # Mock embeddings and metadata
        paper_ids = [f"paper:{i}" for i in range(10)]
        mock_store.get_embedding.side_effect = [sample_embeddings[i] for i in range(10)]
        mock_store.get_metadata.return_value = {
            "title": "Test Paper",
            "abstract": "Test abstract",
        }

        # Create clusterer and cluster
        clusterer = PaperClusterer()
        clusters = clusterer.cluster_papers(paper_ids, query="test", n_clusters=None)

        # Should create 3 clusters (auto-detected)
        assert len(clusters) == 3

        # All paper IDs should be assigned
        all_assigned_ids = []
        for cluster in clusters:
            all_assigned_ids.extend(cluster.paper_ids)
        assert len(all_assigned_ids) == 10

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_papers_with_fixed_k(self, mock_get_vector_store, sample_embeddings):
        """Test clustering with fixed k."""
        # Mock vector store
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        # Mock embeddings and metadata
        paper_ids = [f"paper:{i}" for i in range(10)]
        mock_store.get_embedding.side_effect = [sample_embeddings[i] for i in range(10)]
        mock_store.get_metadata.return_value = {
            "title": "Test Paper",
            "abstract": "Test abstract",
        }

        # Create clusterer and cluster with fixed k=2
        clusterer = PaperClusterer()
        clusters = clusterer.cluster_papers(paper_ids, query="test", n_clusters=2)

        # Should create 2 clusters
        assert len(clusters) == 2

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_papers_too_few_raises(self, mock_get_vector_store):
        """Test clustering with too few papers raises error."""
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        clusterer = PaperClusterer()

        with pytest.raises(ValueError, match="Need at least 2 papers"):
            clusterer.cluster_papers(["paper:1"], query="test")

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_papers_missing_embeddings_raises(self, mock_get_vector_store):
        """Test clustering when embeddings are missing."""
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        # Mock missing embeddings
        mock_store.get_embedding.return_value = None

        clusterer = PaperClusterer()
        paper_ids = [f"paper:{i}" for i in range(5)]

        with pytest.raises(ValueError, match="Need at least 2 papers with embeddings"):
            clusterer.cluster_papers(paper_ids, query="test")

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_papers_skips_missing_embeddings(
        self, mock_get_vector_store, sample_embeddings
    ):
        """Test that papers without embeddings are skipped."""
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        # Mock: first 2 papers have no embeddings, rest have embeddings
        paper_ids = [f"paper:{i}" for i in range(12)]
        embeddings_iter = [None, None] + [sample_embeddings[i] for i in range(10)]
        mock_store.get_embedding.side_effect = embeddings_iter
        mock_store.get_metadata.return_value = {
            "title": "Test Paper",
            "abstract": "Test abstract",
        }

        clusterer = PaperClusterer()
        clusters = clusterer.cluster_papers(paper_ids, query="test")

        # Should cluster only 10 papers (skipping 2 without embeddings)
        all_assigned_ids = []
        for cluster in clusters:
            all_assigned_ids.extend(cluster.paper_ids)
        assert len(all_assigned_ids) == 10

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_papers_generates_labels(
        self, mock_get_vector_store, sample_embeddings
    ):
        """Test that cluster labels are generated."""
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        paper_ids = [f"paper:{i}" for i in range(10)]
        mock_store.get_embedding.side_effect = [sample_embeddings[i] for i in range(10)]
        mock_store.get_metadata.return_value = {
            "title": "Machine Learning Deep Learning",
            "abstract": "Neural networks for classification",
        }

        clusterer = PaperClusterer()
        clusters = clusterer.cluster_papers(paper_ids, query="test")

        # All clusters should have labels
        for cluster in clusters:
            assert cluster.label is not None
            assert len(cluster.label) > 0

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_papers_assigns_query(
        self, mock_get_vector_store, sample_embeddings
    ):
        """Test that clusters have query assigned."""
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        paper_ids = [f"paper:{i}" for i in range(10)]
        mock_store.get_embedding.side_effect = [sample_embeddings[i] for i in range(10)]
        mock_store.get_metadata.return_value = {
            "title": "Test Paper",
            "abstract": "Test abstract",
        }

        clusterer = PaperClusterer()
        query = "machine learning"
        clusters = clusterer.cluster_papers(paper_ids, query=query)

        # All clusters should have the query
        for cluster in clusters:
            assert cluster.query == query

    @patch("research_agent.features.clustering.clusterer.get_vector_store")
    def test_cluster_assignment_correctness(
        self, mock_get_vector_store, sample_embeddings
    ):
        """Test that papers are assigned to correct clusters."""
        mock_store = MagicMock()
        mock_get_vector_store.return_value = mock_store

        paper_ids = [f"paper:{i}" for i in range(10)]
        mock_store.get_embedding.side_effect = [sample_embeddings[i] for i in range(10)]
        mock_store.get_metadata.return_value = {
            "title": "Test Paper",
            "abstract": "Test abstract",
        }

        clusterer = PaperClusterer()
        # Use fixed k=3 since we know there are 3 clusters
        clusters = clusterer.cluster_papers(paper_ids, query="test", n_clusters=3)

        # Should create 3 clusters
        assert len(clusters) == 3

        # Each paper should be in exactly one cluster
        all_assigned_ids = []
        for cluster in clusters:
            all_assigned_ids.extend(cluster.paper_ids)

        assert len(all_assigned_ids) == 10
        assert len(set(all_assigned_ids)) == 10  # No duplicates


class TestP17AutoKMinClusters:
    """Test P1-7: Auto-K always produces at least 2 clusters."""

    def test_auto_select_k_always_at_least_2(self):
        """Test P1-7: auto_select_k always returns k >= 2."""
        # Even with data that might suggest 1 cluster
        embeddings = np.random.rand(10, 384)

        k = auto_select_k(embeddings, min_k=2, max_k=10)

        # Must always be at least 2
        assert k >= 2

    def test_auto_select_k_min_k_enforced(self):
        """Test P1-7: min_k is enforced even if passed as 1."""
        embeddings = np.random.rand(10, 384)

        # Even if caller passes min_k=1, should be forced to 2
        k = auto_select_k(embeddings, min_k=1, max_k=10)

        assert k >= 2

    def test_auto_select_k_with_uniform_data(self):
        """Test P1-7: Uniform data still gets at least 2 clusters."""
        # Create very uniform embeddings (all similar)
        base = np.random.rand(1, 384)
        embeddings = np.tile(base, (10, 1)) + np.random.rand(10, 384) * 0.01

        k = auto_select_k(embeddings, min_k=2, max_k=5)

        # Even for uniform data, should return at least 2
        assert k >= 2

    def test_auto_select_k_with_30_samples(self):
        """Test P1-7: With 30+ samples, k should be >= 2."""
        embeddings = np.random.rand(30, 384)

        k = auto_select_k(embeddings, min_k=2, max_k=10)

        # Should select k >= 2
        assert k >= 2

    def test_auto_select_k_reproducible(self):
        """Test P1-7: Results are reproducible due to fixed random_state."""
        np.random.seed(42)
        embeddings = np.random.rand(20, 384)

        # Run multiple times
        results = [auto_select_k(embeddings.copy(), min_k=2, max_k=5) for _ in range(3)]

        # All should be the same
        assert results[0] == results[1] == results[2]
