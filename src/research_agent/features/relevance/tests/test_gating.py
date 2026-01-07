"""Tests for relevance gating functionality."""

import numpy as np
import pytest

from ....models.paper import ScoredPaper
from ..gating import (
    calculate_coverage_score,
    calculate_purity_score,
    cosine_similarity,
    gate_papers_by_relevance,
)


class TestCosineSimilarity:
    """Tests for cosine_similarity function."""

    def test_identical_vectors(self):
        """Identical vectors should have similarity 1.0."""
        vec = np.array([1.0, 2.0, 3.0])
        assert cosine_similarity(vec, vec) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        """Orthogonal vectors should have similarity 0.0."""
        vec_a = np.array([1.0, 0.0])
        vec_b = np.array([0.0, 1.0])
        assert cosine_similarity(vec_a, vec_b) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        """Opposite vectors should have similarity -1.0."""
        vec_a = np.array([1.0, 0.0])
        vec_b = np.array([-1.0, 0.0])
        assert cosine_similarity(vec_a, vec_b) == pytest.approx(-1.0)

    def test_zero_vector(self):
        """Zero vector should return 0.0 similarity."""
        vec_a = np.array([0.0, 0.0])
        vec_b = np.array([1.0, 1.0])
        assert cosine_similarity(vec_a, vec_b) == 0.0

    def test_normalized_vectors(self):
        """Normalized vectors should have similarity equal to dot product."""
        vec_a = np.array([1.0, 0.0])
        vec_b = np.array([0.707, 0.707])  # ~45 degrees
        sim = cosine_similarity(vec_a, vec_b)
        assert 0.7 < sim < 0.71


class TestCalculateCoverageScore:
    """Tests for calculate_coverage_score function."""

    def test_full_coverage(self):
        """All papers accepted should return 1.0."""
        assert calculate_coverage_score(100, 100) == 1.0

    def test_half_coverage(self):
        """Half papers accepted should return 0.5."""
        assert calculate_coverage_score(100, 50) == 0.5

    def test_no_coverage(self):
        """No papers accepted should return 0.0."""
        assert calculate_coverage_score(100, 0) == 0.0

    def test_empty_input(self):
        """Empty input should return 1.0 (avoid division by zero)."""
        assert calculate_coverage_score(0, 0) == 1.0


class TestGatePapersByRelevance:
    """Tests for gate_papers_by_relevance function."""

    @pytest.fixture
    def sample_papers(self):
        """Create sample scored papers for testing."""
        return [
            ScoredPaper(
                paper_id="paper1",
                title="Machine Learning for Image Classification",
                abstract="This paper presents a deep learning approach to image classification.",
                year=2023,
                source="arxiv",
                query="machine learning",
                rel_score=0.9,
                recency_score=0.8,
                cite_score=0.0,
                total_score=0.75,
                weight_rel=0.6,
                weight_recency=0.4,
                weight_cite=0.0,
            ),
            ScoredPaper(
                paper_id="paper2",
                title="Cooking Recipes Analysis",
                abstract="A comprehensive analysis of Italian cooking recipes and techniques.",
                year=2022,
                source="arxiv",
                query="machine learning",
                rel_score=0.3,
                recency_score=0.6,
                cite_score=0.0,
                total_score=0.35,
                weight_rel=0.6,
                weight_recency=0.4,
                weight_cite=0.0,
            ),
            ScoredPaper(
                paper_id="paper3",
                title="Neural Network Optimization",
                abstract="Advanced optimization techniques for training neural networks.",
                year=2024,
                source="openalex",
                query="machine learning",
                rel_score=0.85,
                recency_score=0.9,
                cite_score=0.0,
                total_score=0.82,
                weight_rel=0.6,
                weight_recency=0.4,
                weight_cite=0.0,
            ),
        ]

    def test_empty_papers_list(self):
        """Empty list should return empty accepted and rejected."""
        accepted, rejected = gate_papers_by_relevance([], "machine learning")
        assert accepted == []
        assert rejected == []

    def test_returns_tuple(self, sample_papers):
        """Should return tuple of (accepted, rejected)."""
        result = gate_papers_by_relevance(sample_papers, "machine learning")
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_all_papers_accounted_for(self, sample_papers):
        """Total accepted + rejected should equal input count."""
        accepted, rejected = gate_papers_by_relevance(
            sample_papers,
            "machine learning",
            hard_threshold=0.0,
            soft_threshold=0.0,
        )
        # With thresholds at 0, all papers should be accepted
        assert len(accepted) + len(rejected) == len(sample_papers)

    def test_rejection_log_structure(self, sample_papers):
        """Rejection records should have required fields."""
        _, rejected = gate_papers_by_relevance(
            sample_papers,
            "quantum physics",  # Unrelated query to force rejections
            hard_threshold=0.9,  # Very high threshold
            soft_threshold=0.95,
        )

        for record in rejected:
            assert "paper_id" in record
            assert "title" in record
            assert "score" in record
            assert "reason" in record

    def test_threshold_ordering_enforced(self, sample_papers):
        """Hard threshold should be lower than soft threshold."""
        # This is a design constraint - hard < soft
        accepted, rejected = gate_papers_by_relevance(
            sample_papers,
            "machine learning",
            hard_threshold=0.25,
            soft_threshold=0.45,
        )
        # Just verify it runs without error
        assert isinstance(accepted, list)
        assert isinstance(rejected, list)

    def test_low_thresholds_accept_all(self, sample_papers):
        """Very low thresholds should accept all papers."""
        accepted, rejected = gate_papers_by_relevance(
            sample_papers,
            "machine learning",
            hard_threshold=0.0,
            soft_threshold=0.01,
        )
        # All should be accepted when soft threshold is near 0
        assert len(accepted) == len(sample_papers)
        assert len(rejected) == 0

    def test_high_thresholds_reject_most(self, sample_papers):
        """Very high thresholds should reject most papers."""
        accepted, rejected = gate_papers_by_relevance(
            sample_papers,
            "completely unrelated query about quantum entanglement",
            hard_threshold=0.9,
            soft_threshold=0.95,
        )
        # Most should be rejected with very high thresholds
        assert len(rejected) >= len(accepted)


class TestCalculatePurityScore:
    """Tests for calculate_purity_score function."""

    def test_empty_papers_returns_one(self):
        """Empty papers list should return 1.0."""
        purity = calculate_purity_score([], "test query")
        assert purity == 1.0

    def test_returns_valid_range(self):
        """Purity score should be between 0 and 1."""
        papers = [
            ScoredPaper(
                paper_id="p1",
                title="Test Paper",
                abstract="Test abstract",
                year=2023,
                source="arxiv",
                query="test query",
                rel_score=0.5,
                recency_score=0.5,
                cite_score=0.0,
                total_score=0.5,
                weight_rel=0.6,
                weight_recency=0.4,
                weight_cite=0.0,
            )
        ]
        purity = calculate_purity_score(papers, "test query", threshold=0.5)
        assert 0.0 <= purity <= 1.0
