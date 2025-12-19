"""Score normalization functions for ranking."""

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def normalize_cosine_similarity(similarity: float) -> float:
    """
    Normalize cosine similarity from [-1, 1] to [0, 1].

    Args:
        similarity: Cosine similarity value (-1 to 1)

    Returns:
        float: Normalized score (0 to 1)

    Example:
        >>> normalize_cosine_similarity(1.0)
        1.0
        >>> normalize_cosine_similarity(0.0)
        0.5
        >>> normalize_cosine_similarity(-1.0)
        0.0
    """
    return (similarity + 1.0) / 2.0


def normalize_year(
    year: Optional[int],
    min_year: int = 2000,
    max_year: int = 2025,
) -> float:
    """
    Normalize year to [0, 1] range.

    More recent papers get higher scores.

    Args:
        year: Publication year (None returns 0.0)
        min_year: Minimum year for normalization (default: 2000)
        max_year: Maximum year for normalization (default: 2025)

    Returns:
        float: Normalized recency score (0 to 1)

    Example:
        >>> normalize_year(2025, min_year=2000, max_year=2025)
        1.0
        >>> normalize_year(2012, min_year=2000, max_year=2025)
        0.48
        >>> normalize_year(2000, min_year=2000, max_year=2025)
        0.0
        >>> normalize_year(None)
        0.0
    """
    if year is None:
        return 0.0

    # Clamp year to range
    year = max(min_year, min(max_year, year))

    # Linear normalization
    if max_year == min_year:
        return 1.0

    return (year - min_year) / (max_year - min_year)


def normalize_citations(
    citations: Optional[int],
    max_citations: int = 10000,
) -> float:
    """
    Normalize citation count using log scaling.

    Log normalization is common in citation analysis as citation
    distributions are highly skewed.

    Args:
        citations: Citation count (None or negative returns 0.0)
        max_citations: Maximum citations for normalization (default: 10000)

    Returns:
        float: Normalized citation score (0 to 1)

    Example:
        >>> normalize_citations(0)
        0.0
        >>> normalize_citations(100, max_citations=10000)
        0.4842...
        >>> normalize_citations(10000, max_citations=10000)
        1.0
        >>> normalize_citations(None)
        0.0
    """
    if citations is None or citations <= 0:
        return 0.0

    # Log normalization: log1p(x) = log(1 + x)
    # This handles 0 citations gracefully
    normalized = np.log1p(citations) / np.log1p(max_citations)

    # Clamp to [0, 1]
    return min(normalized, 1.0)


def minmax_normalize(
    values: List[float],
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> List[float]:
    """
    Min-max normalization to [0, 1] range.

    Args:
        values: List of values to normalize
        min_val: Minimum value (computed from data if None)
        max_val: Maximum value (computed from data if None)

    Returns:
        List[float]: Normalized values

    Raises:
        ValueError: If values list is empty

    Example:
        >>> minmax_normalize([1, 2, 3, 4, 5])
        [0.0, 0.25, 0.5, 0.75, 1.0]
        >>> minmax_normalize([10, 10, 10])
        [0.5, 0.5, 0.5]
    """
    if not values:
        raise ValueError("Cannot normalize empty list")

    # Compute min/max if not provided
    if min_val is None:
        min_val = min(values)
    if max_val is None:
        max_val = max(values)

    # Handle case where all values are the same
    if max_val == min_val:
        return [0.5] * len(values)

    # Normalize
    return [(v - min_val) / (max_val - min_val) for v in values]


def z_score_normalize(values: List[float]) -> List[float]:
    """
    Z-score normalization (standardization).

    Transforms values to have mean=0 and std=1.

    Args:
        values: List of values to normalize

    Returns:
        List[float]: Normalized values

    Raises:
        ValueError: If values list is empty or has zero std deviation

    Example:
        >>> z_score_normalize([1, 2, 3, 4, 5])
        [-1.414..., -0.707..., 0.0, 0.707..., 1.414...]
    """
    if not values:
        raise ValueError("Cannot normalize empty list")

    arr = np.array(values)
    mean = np.mean(arr)
    std = np.std(arr)

    if std == 0:
        raise ValueError("Cannot z-score normalize with zero std deviation")

    return ((arr - mean) / std).tolist()


def validate_weights(
    weight_rel: float,
    weight_recency: float,
    weight_cite: float,
    tolerance: float = 1e-6,
) -> None:
    """
    Validate that ranking weights sum to 1.0.

    Args:
        weight_rel: Relevance weight
        weight_recency: Recency weight
        weight_cite: Citation weight
        tolerance: Acceptable difference from 1.0 (default: 1e-6)

    Raises:
        ValueError: If weights don't sum to 1.0 within tolerance

    Example:
        >>> validate_weights(0.6, 0.2, 0.2)  # OK
        >>> validate_weights(0.5, 0.3, 0.3)  # Raises ValueError
    """
    total = weight_rel + weight_recency + weight_cite

    if abs(total - 1.0) > tolerance:
        raise ValueError(
            f"Weights must sum to 1.0 (±{tolerance}), got {total:.6f} "
            f"(rel={weight_rel}, recency={weight_recency}, cite={weight_cite})"
        )

    if weight_rel < 0 or weight_recency < 0 or weight_cite < 0:
        raise ValueError("All weights must be non-negative")

    if weight_rel > 1 or weight_recency > 1 or weight_cite > 1:
        raise ValueError("All weights must be <= 1.0")
