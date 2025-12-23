"""Paper ranking scorer with weighted scoring algorithm."""

import logging
from typing import List

import numpy as np

from ...embeddings import get_encoder, get_vector_store
from ...models.paper import Paper, ScoredPaper
from .normalizer import (
    normalize_citations,
    normalize_cosine_similarity,
    normalize_year,
    validate_weights,
)

logger = logging.getLogger(__name__)


class PaperScorer:
    """
    Score and rank papers using weighted criteria.

    Combines relevance (cosine similarity), recency (year), and
    citation count into a weighted total score.
    """

    def __init__(self):
        """
        Initialize paper scorer.

        Example:
            >>> scorer = PaperScorer()
            >>> scored = scorer.score_papers(papers, query="machine learning")
        """
        self.encoder = get_encoder()
        self.vector_store = get_vector_store()

    def score_papers(
        self,
        papers: List[Paper],
        query: str,
        weight_rel: float = 0.6,
        weight_recency: float = 0.2,
        weight_cite: float = 0.2,
    ) -> List[ScoredPaper]:
        """
        Score papers using weighted formula.

        Formula:
            total_score = w_rel * relevance + w_rec * recency + w_cite * citations

        where:
            - relevance: cosine similarity between query and abstract embeddings
            - recency: normalized publication year (2000-2025 range)
            - citations: log-normalized citation count

        Args:
            papers: List of papers to score
            query: Search query for relevance scoring
            weight_rel: Relevance weight (default: 0.6)
            weight_recency: Recency weight (default: 0.2)
            weight_cite: Citation weight (default: 0.2)

        Returns:
            List[ScoredPaper]: Scored papers sorted by total_score descending

        Raises:
            ValueError: If weights don't sum to 1.0 or papers list is empty

        Example:
            >>> scorer = PaperScorer()
            >>> papers = [paper1, paper2, paper3]
            >>> scored = scorer.score_papers(
            ...     papers,
            ...     query="deep learning",
            ...     weight_rel=0.7,
            ...     weight_recency=0.2,
            ...     weight_cite=0.1
            ... )
            >>> print(scored[0].total_score)  # Highest scoring paper
        """
        if not papers:
            raise ValueError("Cannot score empty list of papers")

        # Validate weights
        validate_weights(weight_rel, weight_recency, weight_cite)

        logger.info(
            f"Scoring {len(papers)} papers with weights: "
            f"rel={weight_rel}, recency={weight_recency}, cite={weight_cite}"
        )

        # Encode query
        query_embedding = self.encoder.encode(query)

        # Score each paper
        scored_papers = []
        for paper in papers:
            # Calculate individual scores
            rel_score = self._calculate_relevance(paper, query_embedding)
            recency_score = self._calculate_recency(paper)
            cite_score = self._calculate_citation_score(paper)

            # Handle missing citation data by renormalizing weights
            # If paper has no citation data (common for arXiv), redistribute
            # citation weight proportionally to rel/recency
            effective_weight_rel = weight_rel
            effective_weight_recency = weight_recency
            effective_weight_cite = weight_cite
            weights_redistributed = False

            if paper.citations is None or (paper.source == "arxiv" and paper.citations == 0):
                logger.debug(
                    f"Paper {paper.paper_id} has no citation data, "
                    f"redistributing citation weight ({weight_cite:.2f})"
                )
                # Redistribute citation weight proportionally to rel/recency
                # If rel=0.6, recency=0.2, cite=0.2, and cite is unavailable,
                # then rel becomes 0.6 + 0.2*(0.6/0.8) = 0.75,
                # recency becomes 0.2 + 0.2*(0.2/0.8) = 0.25
                rel_recency_sum = weight_rel + weight_recency
                if rel_recency_sum > 0:
                    effective_weight_rel = weight_rel + weight_cite * (weight_rel / rel_recency_sum)
                    effective_weight_recency = weight_recency + weight_cite * (
                        weight_recency / rel_recency_sum
                    )
                    effective_weight_cite = 0.0
                    cite_score = 0.0  # Set to 0 since we're not using it
                    weights_redistributed = True
                else:
                    # Edge case: both rel and recency are 0, cite is 1.0
                    # Can't redistribute, so just use cite_score=0
                    effective_weight_cite = 0.0
                    cite_score = 0.0
                    weights_redistributed = True

            # Calculate weighted total
            total_score = (
                effective_weight_rel * rel_score
                + effective_weight_recency * recency_score
                + effective_weight_cite * cite_score
            )

            # Create ScoredPaper (store original and effective weights)
            scored_paper = ScoredPaper(
                **paper.model_dump(),
                query=query,
                rel_score=rel_score,
                recency_score=recency_score,
                cite_score=cite_score,
                total_score=total_score,
                weight_rel=weight_rel,  # Store original weights
                weight_recency=weight_recency,
                weight_cite=weight_cite,
                effective_weight_rel=effective_weight_rel,
                effective_weight_recency=effective_weight_recency,
                effective_weight_cite=effective_weight_cite,
                weights_redistributed=weights_redistributed,
            )
            scored_papers.append(scored_paper)

        # Sort by total_score descending with tie-breakers (P1-8 fix)
        # Tie-break order: total_score desc, year desc, title asc
        scored_papers.sort(
            key=lambda x: (
                -x.total_score,  # Primary: highest score first
                -(x.year or 0),  # Secondary: most recent year first
                x.title.lower(),  # Tertiary: alphabetical by title
            )
        )

        logger.info(
            f"Scored {len(scored_papers)} papers. "
            f"Top score: {scored_papers[0].total_score:.4f}, "
            f"Bottom score: {scored_papers[-1].total_score:.4f}"
        )

        return scored_papers

    def _calculate_relevance(
        self,
        paper: Paper,
        query_embedding: np.ndarray,
    ) -> float:
        """
        Calculate relevance score using cosine similarity.

        Args:
            paper: Paper to score
            query_embedding: Query embedding vector

        Returns:
            float: Relevance score (0 to 1)
        """
        # Get or compute paper abstract embedding
        paper_embedding = self.vector_store.get_embedding(paper.paper_id)

        if paper_embedding is None:
            # Embedding not in store - compute it
            paper_embedding = self.encoder.encode(paper.abstract)

        # Compute cosine similarity
        # Embeddings are already normalized by encoder
        similarity = np.dot(query_embedding, paper_embedding)

        # Normalize to [0, 1]
        normalized = normalize_cosine_similarity(similarity)

        return float(normalized)

    def _calculate_recency(self, paper: Paper) -> float:
        """
        Calculate recency score based on publication year.

        Args:
            paper: Paper to score

        Returns:
            float: Recency score (0 to 1)
        """
        return normalize_year(paper.year, min_year=2000, max_year=2025)

    def _calculate_citation_score(self, paper: Paper) -> float:
        """
        Calculate citation score using log normalization.

        Args:
            paper: Paper to score

        Returns:
            float: Citation score (0 to 1)
        """
        return normalize_citations(paper.citations, max_citations=10000)


def get_scorer() -> PaperScorer:
    """
    Get paper scorer instance.

    Returns:
        PaperScorer: Scorer instance

    Example:
        >>> scorer = get_scorer()
        >>> scored = scorer.score_papers(papers, "query")
    """
    return PaperScorer()
