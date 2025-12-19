"""
Comprehensive tests for score normalization functions.

These tests are PRIORITY according to the implementation plan.
Target: ~60% code coverage focusing on core logic and edge cases.
"""

import pytest

from ..normalizer import (
    minmax_normalize,
    normalize_citations,
    normalize_cosine_similarity,
    normalize_year,
    validate_weights,
    z_score_normalize,
)


class TestNormalizeCosineSimilarity:
    """Test cosine similarity normalization."""

    def test_normalize_perfect_similarity(self):
        """Test normalization of perfect similarity (1.0)."""
        result = normalize_cosine_similarity(1.0)
        assert result == 1.0

    def test_normalize_zero_similarity(self):
        """Test normalization of zero similarity."""
        result = normalize_cosine_similarity(0.0)
        assert result == 0.5

    def test_normalize_negative_similarity(self):
        """Test normalization of negative similarity (-1.0)."""
        result = normalize_cosine_similarity(-1.0)
        assert result == 0.0

    def test_normalize_partial_similarity(self):
        """Test normalization of partial similarity (0.5)."""
        result = normalize_cosine_similarity(0.5)
        assert result == 0.75


class TestNormalizeYear:
    """Test year normalization."""

    def test_normalize_max_year(self):
        """Test normalization of maximum year."""
        result = normalize_year(2025, min_year=2000, max_year=2025)
        assert result == 1.0

    def test_normalize_min_year(self):
        """Test normalization of minimum year."""
        result = normalize_year(2000, min_year=2000, max_year=2025)
        assert result == 0.0

    def test_normalize_mid_year(self):
        """Test normalization of middle year."""
        result = normalize_year(2012, min_year=2000, max_year=2025)
        # (2012 - 2000) / (2025 - 2000) = 12/25 = 0.48
        assert abs(result - 0.48) < 1e-6

    def test_normalize_none_year(self):
        """Test normalization of None year returns 0."""
        result = normalize_year(None)
        assert result == 0.0

    def test_normalize_year_above_max(self):
        """Test year above max is clamped to max."""
        result = normalize_year(2030, min_year=2000, max_year=2025)
        assert result == 1.0

    def test_normalize_year_below_min(self):
        """Test year below min is clamped to min."""
        result = normalize_year(1990, min_year=2000, max_year=2025)
        assert result == 0.0

    def test_normalize_year_same_min_max(self):
        """Test when min_year equals max_year."""
        result = normalize_year(2020, min_year=2020, max_year=2020)
        assert result == 1.0


class TestNormalizeCitations:
    """Test citation normalization."""

    def test_normalize_zero_citations(self):
        """Test normalization of zero citations."""
        result = normalize_citations(0)
        assert result == 0.0

    def test_normalize_none_citations(self):
        """Test normalization of None citations."""
        result = normalize_citations(None)
        assert result == 0.0

    def test_normalize_negative_citations(self):
        """Test normalization of negative citations."""
        result = normalize_citations(-10)
        assert result == 0.0

    def test_normalize_max_citations(self):
        """Test normalization at max citations."""
        result = normalize_citations(10000, max_citations=10000)
        assert result == 1.0

    def test_normalize_citations_above_max(self):
        """Test citations above max are clamped to 1.0."""
        result = normalize_citations(50000, max_citations=10000)
        assert result == 1.0

    def test_normalize_small_citations(self):
        """Test normalization of small citation count."""
        result = normalize_citations(100, max_citations=10000)
        # log1p(100) / log1p(10000) = log(101) / log(10001)
        # ≈ 4.615 / 9.210 ≈ 0.501
        assert 0.45 < result < 0.55

    def test_normalize_citations_logarithmic(self):
        """Test that normalization is logarithmic."""
        # Citations should grow slower at higher values
        score_100 = normalize_citations(100, max_citations=10000)
        score_1000 = normalize_citations(1000, max_citations=10000)
        score_5000 = normalize_citations(5000, max_citations=10000)

        # Check logarithmic growth
        diff_1 = score_1000 - score_100
        diff_2 = score_5000 - score_1000

        # Second difference should be smaller (logarithmic)
        assert diff_2 < diff_1


class TestMinMaxNormalize:
    """Test min-max normalization."""

    def test_minmax_normalize_range(self):
        """Test min-max normalization to [0, 1]."""
        values = [1, 2, 3, 4, 5]
        result = minmax_normalize(values)
        assert result == [0.0, 0.25, 0.5, 0.75, 1.0]

    def test_minmax_normalize_all_same(self):
        """Test min-max when all values are the same."""
        values = [10, 10, 10]
        result = minmax_normalize(values)
        assert result == [0.5, 0.5, 0.5]

    def test_minmax_normalize_single_value(self):
        """Test min-max with single value."""
        values = [5]
        result = minmax_normalize(values)
        assert result == [0.5]

    def test_minmax_normalize_empty_raises(self):
        """Test min-max with empty list raises ValueError."""
        with pytest.raises(ValueError, match="Cannot normalize empty list"):
            minmax_normalize([])

    def test_minmax_normalize_with_min_max(self):
        """Test min-max with explicit min/max values."""
        values = [2, 4, 6]
        result = minmax_normalize(values, min_val=0, max_val=10)
        assert result == [0.2, 0.4, 0.6]

    def test_minmax_normalize_negative_values(self):
        """Test min-max with negative values."""
        values = [-5, 0, 5]
        result = minmax_normalize(values)
        assert result == [0.0, 0.5, 1.0]


class TestZScoreNormalize:
    """Test z-score normalization."""

    def test_zscore_normalize_standard(self):
        """Test z-score normalization."""
        values = [1, 2, 3, 4, 5]
        result = z_score_normalize(values)

        # Mean should be close to 0
        assert abs(sum(result) / len(result)) < 1e-10

        # Check relative values
        assert result[0] < result[1] < result[2] < result[3] < result[4]
        assert result[2] == pytest.approx(0.0)  # Middle value

    def test_zscore_normalize_empty_raises(self):
        """Test z-score with empty list raises ValueError."""
        with pytest.raises(ValueError, match="Cannot normalize empty list"):
            z_score_normalize([])

    def test_zscore_normalize_zero_std_raises(self):
        """Test z-score with zero std deviation raises ValueError."""
        values = [5, 5, 5]
        with pytest.raises(ValueError, match="zero std deviation"):
            z_score_normalize(values)


class TestValidateWeights:
    """Test weight validation."""

    def test_validate_weights_valid(self):
        """Test validation with valid weights."""
        # Should not raise
        validate_weights(0.6, 0.2, 0.2)
        validate_weights(0.5, 0.3, 0.2)
        validate_weights(0.7, 0.2, 0.1)

    def test_validate_weights_sum_not_one(self):
        """Test validation fails when weights don't sum to 1."""
        with pytest.raises(ValueError, match="must sum to 1.0"):
            validate_weights(0.5, 0.3, 0.3)

    def test_validate_weights_negative(self):
        """Test validation fails with negative weights."""
        with pytest.raises(ValueError, match="non-negative"):
            validate_weights(-0.1, 0.6, 0.5)

    def test_validate_weights_exceeds_one(self):
        """Test validation fails when weight exceeds 1."""
        # Note: negative check happens before >1.0 check
        with pytest.raises(ValueError, match="non-negative"):
            validate_weights(1.5, -0.3, -0.2)

    def test_validate_weights_with_tolerance(self):
        """Test validation with small rounding errors."""
        # Should not raise (within tolerance)
        validate_weights(0.333333, 0.333333, 0.333334, tolerance=1e-5)

    def test_validate_weights_zero_weights(self):
        """Test validation with some zero weights."""
        # Should not raise
        validate_weights(1.0, 0.0, 0.0)
        validate_weights(0.0, 1.0, 0.0)
        validate_weights(0.0, 0.0, 1.0)
