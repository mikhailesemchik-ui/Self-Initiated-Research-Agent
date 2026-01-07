"""Relevance gating to filter off-topic papers before clustering/report generation."""

import logging
from typing import TypedDict

import numpy as np

from ...embeddings import get_encoder, get_vector_store
from ...models.paper import ScoredPaper

logger = logging.getLogger(__name__)

# Default thresholds (cosine similarity, 0-1 scale for normalized embeddings)
DEFAULT_HARD_THRESHOLD = 0.25  # Below this: definitely off-topic
DEFAULT_SOFT_THRESHOLD = 0.45  # Above this: definitely on-topic


class RejectionRecord(TypedDict):
    """Record of a rejected paper."""

    paper_id: str
    title: str
    score: float
    reason: str


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Args:
        vec_a: First vector
        vec_b: Second vector

    Returns:
        Cosine similarity score (0-1 for normalized vectors)

    Example:
        >>> a = np.array([1.0, 0.0])
        >>> b = np.array([0.0, 1.0])
        >>> cosine_similarity(a, b)
        0.0
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(dot_product / (norm_a * norm_b))


def gate_papers_by_relevance(
    papers: list[ScoredPaper],
    query: str,
    hard_threshold: float = DEFAULT_HARD_THRESHOLD,
    soft_threshold: float = DEFAULT_SOFT_THRESHOLD,
    use_llm_fallback: bool = False,
) -> tuple[list[ScoredPaper], list[RejectionRecord]]:
    """
    Filter papers by relevance to the query using embedding similarity.

    Papers below hard_threshold are rejected.
    Papers above soft_threshold are accepted.
    Papers between thresholds are in the "ambiguous zone":
      - If use_llm_fallback=True: LLM decides (not yet implemented)
      - If use_llm_fallback=False: Accept them (conservative default)

    Args:
        papers: List of scored papers to filter
        query: Original search query
        hard_threshold: Papers below this similarity are rejected
        soft_threshold: Papers above this similarity are accepted
        use_llm_fallback: Use LLM for ambiguous papers (not yet implemented)

    Returns:
        Tuple of (accepted_papers, rejection_log)

    Example:
        >>> papers = [paper1, paper2, paper3]
        >>> accepted, rejected = gate_papers_by_relevance(papers, "machine learning")
        >>> print(f"Accepted {len(accepted)}, rejected {len(rejected)}")
    """
    if not papers:
        return [], []

    encoder = get_encoder()
    vector_store = get_vector_store()

    # Encode query
    query_embedding = encoder.encode(query)

    accepted: list[ScoredPaper] = []
    rejected: list[RejectionRecord] = []
    ambiguous: list[tuple[ScoredPaper, float]] = []

    for paper in papers:
        # Try to get existing embedding from store
        paper_embedding = vector_store.get_embedding(paper.paper_id)

        if paper_embedding is None:
            # Embed on the fly using title + abstract
            text = f"{paper.title}. {paper.abstract or ''}"
            paper_embedding = encoder.encode(text)

        # Calculate similarity
        score = cosine_similarity(query_embedding, paper_embedding)

        if score < hard_threshold:
            rejected.append(
                RejectionRecord(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    score=round(score, 4),
                    reason="below_hard_threshold",
                )
            )
        elif score >= soft_threshold:
            accepted.append(paper)
        else:
            # Ambiguous zone
            ambiguous.append((paper, score))

    # Handle ambiguous papers
    if ambiguous:
        if use_llm_fallback:
            # TODO: Implement LLM relevance check for ambiguous papers
            # For now, accept them (conservative approach)
            logger.warning(
                f"LLM fallback not yet implemented. "
                f"Accepting {len(ambiguous)} ambiguous papers."
            )
            for paper, _score in ambiguous:
                accepted.append(paper)
        else:
            # Accept ambiguous papers (conservative default)
            for paper, _score in ambiguous:
                accepted.append(paper)

    logger.info(
        f"Relevance gate: {len(accepted)} accepted, {len(rejected)} rejected, "
        f"{len(ambiguous)} ambiguous (thresholds: hard={hard_threshold}, soft={soft_threshold})"
    )

    return accepted, rejected


def calculate_purity_score(
    papers: list[ScoredPaper],
    query: str,
    threshold: float = 0.4,
) -> float:
    """
    Calculate purity score: percentage of papers above relevance threshold.

    Args:
        papers: List of papers to evaluate
        query: Query to compare against
        threshold: Similarity threshold for "relevant"

    Returns:
        Purity score (0.0-1.0)

    Example:
        >>> purity = calculate_purity_score(papers, "machine learning")
        >>> print(f"Purity: {purity:.2%}")
    """
    if not papers:
        return 1.0

    encoder = get_encoder()
    vector_store = get_vector_store()
    query_embedding = encoder.encode(query)

    relevant_count = 0
    for paper in papers:
        paper_embedding = vector_store.get_embedding(paper.paper_id)
        if paper_embedding is None:
            text = f"{paper.title}. {paper.abstract or ''}"
            paper_embedding = encoder.encode(text)

        score = cosine_similarity(query_embedding, paper_embedding)
        if score >= threshold:
            relevant_count += 1

    return relevant_count / len(papers)


def calculate_coverage_score(original_count: int, accepted_count: int) -> float:
    """
    Calculate coverage score: percentage of papers retained after gating.

    Args:
        original_count: Number of papers before gating
        accepted_count: Number of papers after gating

    Returns:
        Coverage score (0.0-1.0)

    Example:
        >>> coverage = calculate_coverage_score(100, 75)
        >>> print(f"Coverage: {coverage:.2%}")  # 75%
    """
    if original_count == 0:
        return 1.0
    return accepted_count / original_count
