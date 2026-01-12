"""Relevance gating to filter off-topic papers before clustering/report generation."""

import logging
import re
from typing import TypedDict

import numpy as np

from ...embeddings import get_encoder, get_vector_store
from ...models.paper import ScoredPaper

logger = logging.getLogger(__name__)

# Default thresholds (cosine similarity, 0-1 scale for normalized embeddings)
# Raised in Phase 5 to filter polysemous term matches (was 0.35/0.55)
DEFAULT_HARD_THRESHOLD = 0.45  # Below this: definitely off-topic
DEFAULT_SOFT_THRESHOLD = 0.65  # Above this: definitely on-topic

# Extra threshold penalty for compound queries when phrase not found
# Applied when query is multi-word but doesn't appear as phrase in paper
PHRASE_MISMATCH_PENALTY = 0.15

# Stopwords to ignore when detecting compound queries
_QUERY_STOPWORDS = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "with", "to"}


class RejectionRecord(TypedDict):
    """Record of a rejected paper."""

    paper_id: str
    title: str
    score: float
    reason: str


def is_compound_query(query: str) -> bool:
    """
    Check if query is a compound technical term (multi-word, no stopwords).

    Compound queries like "measure theory" or "algebraic topology" need
    phrase-based matching, not just word overlap.

    Args:
        query: Search query

    Returns:
        bool: True if query appears to be a compound term

    Example:
        >>> is_compound_query("measure theory")
        True
        >>> is_compound_query("the theory of measures")
        False
        >>> is_compound_query("machine learning")
        True
    """
    words = query.lower().split()

    # Must have 2-4 words
    if len(words) < 2 or len(words) > 4:
        return False

    # Filter out stopwords
    content_words = [w for w in words if w not in _QUERY_STOPWORDS]

    # Need at least 2 content words
    return len(content_words) >= 2


def query_appears_as_phrase(query: str, text: str) -> bool:
    """
    Check if multi-word query appears as a phrase in text.

    Handles variants like hyphenation and word order reversal.

    Args:
        query: Multi-word search query
        text: Text to search in (title + abstract)

    Returns:
        bool: True if query or variant appears as phrase

    Example:
        >>> query_appears_as_phrase("measure theory", "We study measure theory...")
        True
        >>> query_appears_as_phrase("measure theory", "theory of measures is...")
        True
        >>> query_appears_as_phrase("measure theory", "Cognitive Load Theory Measuring")
        False
    """
    query_lower = query.lower().strip()
    text_lower = text.lower()

    # Direct phrase match
    if query_lower in text_lower:
        return True

    # Hyphenated variant: "measure theory" → "measure-theory"
    hyphenated = query_lower.replace(" ", "-")
    if hyphenated in text_lower:
        return True

    # Word-by-word matching with adjacency check
    words = query_lower.split()
    if len(words) == 2:
        word1, word2 = words

        # Reversed with "of": "measure theory" → "theory of measure(s)"
        # Use regex to match with optional plural
        reversed_pattern = rf"\b{re.escape(word2)}\s+of\s+{re.escape(word1)}s?\b"
        if re.search(reversed_pattern, text_lower):
            return True

        # Adjective form: "algebraic topology" → "topological algebra"
        # Check if words are within 3 words of each other (loose adjacency)
        pattern = rf"\b{re.escape(word1)}\b(?:\s+\S+){{0,2}}\s+{re.escape(word2)}\b"
        if re.search(pattern, text_lower):
            return True

        # Also check reverse order with adjacency
        pattern_rev = rf"\b{re.escape(word2)}\b(?:\s+\S+){{0,2}}\s+{re.escape(word1)}\b"
        if re.search(pattern_rev, text_lower):
            return True

    elif len(words) == 3:
        # For 3-word queries, check if all words appear close together
        # Build pattern: word1 ... word2 ... word3 (within 2 words gap each)
        w1, w2, w3 = words
        pattern = (
            rf"\b{re.escape(w1)}\b(?:\s+\S+){{0,2}}\s+"
            rf"{re.escape(w2)}\b(?:\s+\S+){{0,2}}\s+{re.escape(w3)}\b"
        )
        if re.search(pattern, text_lower):
            return True

    return False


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

    For compound queries (e.g., "measure theory"), applies stricter thresholds
    to papers that don't contain the query as a phrase. This prevents polysemy
    issues where "Cognitive Load Theory...Measuring" matches "measure theory".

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

    # Check if this is a compound query requiring phrase matching
    compound_query = is_compound_query(query)
    if compound_query:
        logger.debug(f"Compound query detected: '{query}' - applying phrase matching")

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

        # Determine effective thresholds
        effective_hard = hard_threshold
        effective_soft = soft_threshold

        # For compound queries, check if phrase appears in paper
        if compound_query:
            paper_text = f"{paper.title} {paper.abstract or ''}"
            phrase_found = query_appears_as_phrase(query, paper_text)

            if not phrase_found:
                # Paper doesn't contain the compound term as a phrase
                # Apply stricter thresholds to filter polysemy matches
                effective_hard = hard_threshold + PHRASE_MISMATCH_PENALTY
                effective_soft = soft_threshold + PHRASE_MISMATCH_PENALTY
                logger.debug(
                    f"Phrase '{query}' not found in '{paper.title[:50]}...' - "
                    f"using stricter thresholds ({effective_hard}/{effective_soft})"
                )

        if score < effective_hard:
            rejected.append(
                RejectionRecord(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    score=round(score, 4),
                    reason="below_hard_threshold" if effective_hard == hard_threshold
                    else "phrase_mismatch",
                )
            )
        elif score >= effective_soft:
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
