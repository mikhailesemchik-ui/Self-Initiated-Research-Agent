"""Tests for vector store.

Tests P2-14: Index bloat prevention with prune and clear functionality.
"""

import tempfile
import shutil
import pytest
from unittest.mock import patch, MagicMock

import numpy as np

from ..store import ChromaVectorStore


@pytest.fixture
def temp_chroma_path():
    """Create a temporary directory for Chroma storage."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_settings(temp_chroma_path):
    """Mock settings with temporary Chroma path."""
    from pathlib import Path

    mock = MagicMock()
    mock.chroma_path = Path(temp_chroma_path)
    return mock


class TestP214IndexBloatPrevention:
    """Test P2-14: Index bloat prevention."""

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_prune_if_needed_under_limit(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test P2-14: prune_if_needed does nothing when under limit."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = np.random.rand(5, 384)
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_prune_under")

        # Add 5 papers
        store.add_papers(
            paper_ids=["p1", "p2", "p3", "p4", "p5"],
            abstracts=["a1", "a2", "a3", "a4", "a5"],
        )

        # Count before prune
        count_before = store.count()

        # Prune with limit of 10 (should do nothing)
        store.prune_if_needed(max_embeddings=10)

        # Count should be unchanged
        assert store.count() == count_before

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_prune_if_needed_over_limit(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test P2-14: prune_if_needed removes old embeddings when over limit."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = np.random.rand(10, 384)
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_prune_over")

        # Add 10 papers
        store.add_papers(
            paper_ids=[f"p{i}" for i in range(10)],
            abstracts=[f"abstract {i}" for i in range(10)],
        )

        assert store.count() == 10

        # Prune with limit of 5
        store.prune_if_needed(max_embeddings=5)

        # Should have exactly 5 embeddings
        assert store.count() == 5

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_clear_removes_all_embeddings(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test P2-14: clear() removes all embeddings."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = np.random.rand(5, 384)
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_clear")

        # Add papers
        store.add_papers(
            paper_ids=["p1", "p2", "p3", "p4", "p5"],
            abstracts=["a1", "a2", "a3", "a4", "a5"],
        )

        assert store.count() == 5

        # Clear
        store.clear()

        # Should have 0 embeddings
        assert store.count() == 0

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_add_papers_auto_prunes(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test P2-14: add_papers automatically prunes when exceeding limit."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_auto_prune")

        # Mock to add papers in batches
        # First batch: 800 papers
        mock_encoder.encode_batch.return_value = np.random.rand(800, 384)
        store.add_papers(
            paper_ids=[f"p{i}" for i in range(800)],
            abstracts=[f"abstract {i}" for i in range(800)],
        )

        assert store.count() == 800

        # Second batch: 300 more papers (total 1100, should prune to 1000)
        mock_encoder.encode_batch.return_value = np.random.rand(300, 384)
        store.add_papers(
            paper_ids=[f"p{i}" for i in range(800, 1100)],
            abstracts=[f"abstract {i}" for i in range(800, 1100)],
        )

        # Should have been pruned to 1000
        assert store.count() <= 1000

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_count_returns_correct_value(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test that count() returns correct number of embeddings."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = np.random.rand(3, 384)
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_count")

        assert store.count() == 0

        store.add_papers(
            paper_ids=["p1", "p2", "p3"],
            abstracts=["a1", "a2", "a3"],
        )

        assert store.count() == 3

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_delete_papers_reduces_count(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test that delete_papers reduces count correctly."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = np.random.rand(5, 384)
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_delete")

        store.add_papers(
            paper_ids=["p1", "p2", "p3", "p4", "p5"],
            abstracts=["a1", "a2", "a3", "a4", "a5"],
        )

        assert store.count() == 5

        store.delete_papers(["p1", "p2"])

        assert store.count() == 3


class TestVectorStoreOperations:
    """Test basic vector store operations."""

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_exists_returns_correct_value(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test exists() returns correct boolean."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = np.random.rand(2, 384)
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_exists")

        store.add_papers(
            paper_ids=["p1", "p2"],
            abstracts=["a1", "a2"],
        )

        assert store.exists("p1") is True
        assert store.exists("p2") is True
        assert store.exists("p3") is False

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_get_embedding_returns_array(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test get_embedding returns numpy array."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = np.random.rand(1, 384)
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_get_emb")

        store.add_papers(
            paper_ids=["p1"],
            abstracts=["abstract 1"],
        )

        embedding = store.get_embedding("p1")

        assert embedding is not None
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)

    @patch("research_agent.embeddings.store.get_settings")
    @patch("research_agent.embeddings.store.get_encoder")
    def test_get_embedding_returns_none_for_missing(
        self, mock_get_encoder, mock_get_settings, mock_settings
    ):
        """Test get_embedding returns None for missing paper."""
        mock_get_settings.return_value = mock_settings
        mock_encoder = MagicMock()
        mock_get_encoder.return_value = mock_encoder

        store = ChromaVectorStore(collection_name="test_get_missing")

        embedding = store.get_embedding("nonexistent")

        assert embedding is None
