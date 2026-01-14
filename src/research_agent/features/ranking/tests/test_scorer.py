"""
Comprehensive tests for paper scoring.

These tests are PRIORITY according to the implementation plan.
Focus on: weight validation, relevance, recency, citations, total scores, sorting.
"""

import pytest

from ....models.paper import Paper
from ..scorer import PaperScorer


class TestPaperScorerValidation:
    """Test scorer input validation."""

    def test_score_empty_papers_raises(self):
        """Test scoring empty list raises ValueError."""
        scorer = PaperScorer()
        with pytest.raises(ValueError, match="Cannot score empty list"):
            scorer.score_papers([], query="test")

    def test_score_invalid_weights_raises(self):
        """Test invalid weights raise ValueError."""
        scorer = PaperScorer()
        papers = [
            Paper(
                paper_id="test:1",
                title="Test",
                abstract="Test abstract",
                year=2024,
                citations=10,
                source="arxiv",
            )
        ]

        # Weights don't sum to 1.0
        with pytest.raises(ValueError, match="must sum to 1.0"):
            scorer.score_papers(
                papers, query="test", weight_rel=0.5, weight_recency=0.3, weight_cite=0.3
            )

    def test_score_negative_weights_raises(self):
        """Test negative weights raise ValueError."""
        scorer = PaperScorer()
        papers = [
            Paper(
                paper_id="test:1",
                title="Test",
                abstract="Test abstract",
                year=2024,
                citations=10,
                source="arxiv",
            )
        ]

        with pytest.raises(ValueError, match="non-negative"):
            scorer.score_papers(
                papers, query="test", weight_rel=-0.1, weight_recency=0.6, weight_cite=0.5
            )


class TestPaperScorerRecency:
    """Test recency scoring."""

    def test_recency_score_recent_paper(self, paper_zero_citations):
        """Test recent paper (2024) gets high recency score."""
        scorer = PaperScorer()
        # Set weights to isolate recency (recency=1.0, others=0.0)
        scored = scorer.score_papers(
            [paper_zero_citations],
            query="test",
            weight_rel=0.0,
            weight_recency=1.0,
            weight_cite=0.0,
        )

        # 2024 year with range 2000-2025 should give high score
        # (2024-2000)/(2025-2000) = 24/25 = 0.96
        assert scored[0].recency_score == pytest.approx(0.96, abs=0.01)
        assert scored[0].total_score == pytest.approx(0.96, abs=0.01)

    def test_recency_score_old_paper(self):
        """Test old paper gets low recency score."""
        scorer = PaperScorer()
        paper = Paper(
            paper_id="test:old",
            title="Old Paper",
            abstract="Old abstract",
            year=2000,
            citations=0,
            source="arxiv",
        )

        scored = scorer.score_papers(
            [paper],
            query="test",
            weight_rel=0.0,
            weight_recency=1.0,
            weight_cite=0.0,
        )

        # 2000 is minimum year, should be 0.0
        assert scored[0].recency_score == 0.0
        assert scored[0].total_score == 0.0

    def test_recency_score_no_year(self, paper_no_year):
        """Test paper without year gets 0 recency score."""
        scorer = PaperScorer()
        scored = scorer.score_papers(
            [paper_no_year],
            query="test",
            weight_rel=0.0,
            weight_recency=1.0,
            weight_cite=0.0,
        )

        assert scored[0].recency_score == 0.0
        assert scored[0].total_score == 0.0


class TestPaperScorerCitations:
    """Test citation scoring."""

    def test_citation_score_zero_citations(self, paper_zero_citations):
        """Test paper with 0 citations gets 0 citation score."""
        scorer = PaperScorer()
        scored = scorer.score_papers(
            [paper_zero_citations],
            query="test",
            weight_rel=0.0,
            weight_recency=0.0,
            weight_cite=1.0,
        )

        assert scored[0].cite_score == 0.0
        assert scored[0].total_score == 0.0

    def test_citation_score_none_citations(self, paper_no_citations):
        """Test paper with None citations gets 0 citation score."""
        scorer = PaperScorer()
        scored = scorer.score_papers(
            [paper_no_citations],
            query="test",
            weight_rel=0.0,
            weight_recency=0.0,
            weight_cite=1.0,
        )

        assert scored[0].cite_score == 0.0
        assert scored[0].total_score == 0.0

    def test_citation_score_high_citations(self):
        """Test paper with high citations gets high score."""
        scorer = PaperScorer()
        paper = Paper(
            paper_id="test:highly_cited",
            title="Highly Cited Paper",
            abstract="Very cited abstract",
            year=2020,
            citations=10000,
            source="arxiv",
        )

        scored = scorer.score_papers(
            [paper],
            query="test",
            weight_rel=0.0,
            weight_recency=0.0,
            weight_cite=1.0,
        )

        # 10000 citations (max) should give 1.0
        assert scored[0].cite_score == pytest.approx(1.0, abs=0.01)
        assert scored[0].total_score == pytest.approx(1.0, abs=0.01)

    def test_citation_score_logarithmic(self):
        """Test citation scoring is logarithmic."""
        scorer = PaperScorer()
        paper_100 = Paper(
            paper_id="test:100",
            title="100 Citations",
            abstract="Abstract",
            year=2020,
            citations=100,
            source="arxiv",
        )
        paper_1000 = Paper(
            paper_id="test:1000",
            title="1000 Citations",
            abstract="Abstract",
            year=2020,
            citations=1000,
            source="arxiv",
        )

        scored = scorer.score_papers(
            [paper_100, paper_1000],
            query="test",
            weight_rel=0.0,
            weight_recency=0.0,
            weight_cite=1.0,
        )

        # With logarithmic scaling, 10x citations shouldn't give 10x score
        score_100 = (
            scored[1].cite_score if scored[1].paper_id == "test:100" else scored[0].cite_score
        )
        score_1000 = (
            scored[0].cite_score if scored[0].paper_id == "test:1000" else scored[1].cite_score
        )

        # 10x more citations should give less than 2x the score (due to log)
        assert score_1000 < score_100 * 2


class TestPaperScorerRelevance:
    """Test relevance scoring."""

    def test_relevance_score_similar_text(self):
        """Test papers with similar text to query get high relevance."""
        scorer = PaperScorer()
        paper = Paper(
            paper_id="test:ml",
            title="Machine Learning Study",
            abstract="This paper discusses machine learning and deep learning methods.",
            year=2020,
            citations=0,
            source="arxiv",
        )

        scored = scorer.score_papers(
            [paper],
            query="machine learning deep learning",
            weight_rel=1.0,
            weight_recency=0.0,
            weight_cite=0.0,
        )

        # Should get high relevance score for similar text
        assert scored[0].rel_score > 0.7

    def test_relevance_score_dissimilar_text(self):
        """Test papers with dissimilar text get lower relevance than similar text."""
        scorer = PaperScorer()
        paper_ml = Paper(
            paper_id="test:ml",
            title="Machine Learning Study",
            abstract="This paper discusses machine learning and deep learning methods.",
            year=2020,
            citations=0,
            source="arxiv",
        )
        paper_quantum = Paper(
            paper_id="test:quantum",
            title="Quantum Physics Research",
            abstract="This paper explores quantum mechanics and particle physics.",
            year=2020,
            citations=0,
            source="arxiv",
        )

        scored = scorer.score_papers(
            [paper_ml, paper_quantum],
            query="machine learning deep learning",
            weight_rel=1.0,
            weight_recency=0.0,
            weight_cite=0.0,
        )

        # ML paper should have higher relevance than quantum paper
        ml_score = scored[0].rel_score if scored[0].paper_id == "test:ml" else scored[1].rel_score
        quantum_score = (
            scored[1].rel_score if scored[1].paper_id == "test:quantum" else scored[0].rel_score
        )

        assert ml_score > quantum_score


class TestPaperScorerWeightedScoring:
    """Test weighted total scoring."""

    def test_total_score_calculation(self, sample_papers):
        """Test total score is correctly weighted."""
        scorer = PaperScorer()
        weights = (0.5, 0.3, 0.2)  # rel, recency, cite

        scored = scorer.score_papers(
            sample_papers,
            query="machine learning",
            weight_rel=weights[0],
            weight_recency=weights[1],
            weight_cite=weights[2],
        )

        # Check each paper's total score matches formula
        for paper in scored:
            expected = (
                weights[0] * paper.rel_score
                + weights[1] * paper.recency_score
                + weights[2] * paper.cite_score
            )
            assert paper.total_score == pytest.approx(expected, abs=1e-6)

    def test_different_weights_change_ranking(self, sample_papers):
        """Test different weights change paper ranking."""
        scorer = PaperScorer()

        # Rank with relevance-heavy weights
        scored_rel = scorer.score_papers(
            sample_papers,
            query="machine learning",
            weight_rel=0.8,
            weight_recency=0.1,
            weight_cite=0.1,
        )

        # Rank with citation-heavy weights
        scored_cite = scorer.score_papers(
            sample_papers,
            query="machine learning",
            weight_rel=0.1,
            weight_recency=0.1,
            weight_cite=0.8,
        )

        # Rankings should be different (unless by coincidence)
        # At least check that scores changed
        for i in range(len(sample_papers)):
            assert scored_rel[i].total_score != scored_cite[i].total_score


class TestPaperScorerSorting:
    """Test paper sorting by score."""

    def test_papers_sorted_descending(self, sample_papers):
        """Test papers are sorted by total_score descending."""
        scorer = PaperScorer()
        scored = scorer.score_papers(
            sample_papers,
            query="machine learning",
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        )

        # Check sorted in descending order
        for i in range(len(scored) - 1):
            assert scored[i].total_score >= scored[i + 1].total_score

    def test_highest_score_first(self, sample_papers):
        """Test highest scoring paper is first."""
        scorer = PaperScorer()
        scored = scorer.score_papers(
            sample_papers,
            query="machine learning",
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        )

        # First paper should have highest score
        assert scored[0].total_score == max(p.total_score for p in scored)


class TestPaperScorerScoredPaperModel:
    """Test ScoredPaper model properties."""

    def test_scored_paper_preserves_original_fields(self, sample_papers):
        """Test ScoredPaper preserves all original Paper fields."""
        scorer = PaperScorer()
        original = sample_papers[0]
        scored = scorer.score_papers([original], query="test")[0]

        assert scored.paper_id == original.paper_id
        assert scored.title == original.title
        assert scored.abstract == original.abstract
        assert scored.year == original.year
        assert scored.url == original.url
        assert scored.citations == original.citations
        assert scored.source == original.source

    def test_scored_paper_has_all_scores(self, sample_papers):
        """Test ScoredPaper has all required score fields."""
        scorer = PaperScorer()
        scored = scorer.score_papers(sample_papers, query="test")[0]

        assert hasattr(scored, "rel_score")
        assert hasattr(scored, "recency_score")
        assert hasattr(scored, "cite_score")
        assert hasattr(scored, "total_score")
        assert hasattr(scored, "weight_rel")
        assert hasattr(scored, "weight_recency")
        assert hasattr(scored, "weight_cite")
        assert hasattr(scored, "query")

    def test_scored_paper_scores_in_range(self, sample_papers):
        """Test all scores are in valid [0, 1] range."""
        scorer = PaperScorer()
        scored = scorer.score_papers(sample_papers, query="test")

        for paper in scored:
            assert 0.0 <= paper.rel_score <= 1.0
            assert 0.0 <= paper.recency_score <= 1.0
            assert 0.0 <= paper.cite_score <= 1.0
            assert 0.0 <= paper.total_score <= 1.0


class TestP04CitationWeightRedistribution:
    """Test P0-4: Citation weight redistribution for missing citations."""

    def test_arxiv_no_citations_weight_redistributed(self):
        """Test P0-4: arXiv papers without citations have weight redistributed."""
        scorer = PaperScorer()
        paper = Paper(
            paper_id="arxiv:2401.001",
            title="arXiv Paper",
            abstract="Test abstract about machine learning.",
            year=2024,
            citations=None,  # No citation data
            source="arxiv",
        )

        # With high citation weight that should be redistributed
        scored = scorer.score_papers(
            [paper],
            query="machine learning",
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        )

        # Total score should still be reasonable (not penalized for missing citations)
        # Without redistribution, cite_score=0 would reduce total by 0.2
        # With redistribution, the 0.2 weight goes to rel/recency
        assert scored[0].total_score > 0.5

    def test_s2_with_citations_no_redistribution(self):
        """Test P0-4: S2 papers with citations don't have weight redistributed."""
        scorer = PaperScorer()
        paper = Paper(
            paper_id="s2:abc123",
            title="S2 Paper",
            abstract="Test abstract about machine learning.",
            year=2024,
            citations=100,
            source="s2",
        )

        scored = scorer.score_papers(
            [paper],
            query="machine learning",
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        )

        # Citation score should be > 0 (not redistributed)
        assert scored[0].cite_score > 0

    def test_mixed_papers_fair_ranking(self):
        """Test P0-4: Mixed arXiv/S2 papers ranked fairly."""
        scorer = PaperScorer()
        arxiv_paper = Paper(
            paper_id="arxiv:2401.001",
            title="Machine Learning Survey",
            abstract="Comprehensive survey of machine learning methods.",
            year=2024,
            citations=None,  # No citations
            source="arxiv",
        )
        s2_paper = Paper(
            paper_id="s2:abc123",
            title="Machine Learning Survey",
            abstract="Comprehensive survey of machine learning methods.",
            year=2024,
            citations=10,  # Low citations
            source="s2",
        )

        scored = scorer.score_papers(
            [arxiv_paper, s2_paper],
            query="machine learning survey",
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        )

        # Both should have similar scores (arXiv not penalized)
        scores = [p.total_score for p in scored]
        # Difference should be small (less than 0.2)
        assert abs(scores[0] - scores[1]) < 0.2


class TestP18StableSortOrder:
    """Test P1-8: Stable sort order with tie-breakers."""

    def test_same_score_sorted_by_year(self):
        """Test P1-8: Papers with same score sorted by year (newer first)."""
        scorer = PaperScorer()
        papers = [
            Paper(
                paper_id="p1",
                title="Paper 2020",
                abstract="Same abstract for testing.",
                year=2020,
                citations=100,
                source="s2",
            ),
            Paper(
                paper_id="p2",
                title="Paper 2024",
                abstract="Same abstract for testing.",
                year=2024,
                citations=100,
                source="s2",
            ),
        ]

        # Use only citation weight so relevance/recency don't differ
        scored = scorer.score_papers(
            papers,
            query="test",
            weight_rel=0.0,
            weight_recency=0.0,
            weight_cite=1.0,
        )

        # Both have same cite_score, should be sorted by year desc
        assert scored[0].year == 2024
        assert scored[1].year == 2020

    def test_same_score_same_year_sorted_by_title(self):
        """Test P1-8: Papers with same score and year sorted alphabetically."""
        scorer = PaperScorer()
        papers = [
            Paper(
                paper_id="p1",
                title="Zebra Paper",
                abstract="Test abstract.",
                year=2024,
                citations=100,
                source="s2",
            ),
            Paper(
                paper_id="p2",
                title="Alpha Paper",
                abstract="Test abstract.",
                year=2024,
                citations=100,
                source="s2",
            ),
        ]

        scored = scorer.score_papers(
            papers,
            query="test",
            weight_rel=0.0,
            weight_recency=0.0,
            weight_cite=1.0,
        )

        # Both have same cite_score and year, should be sorted by title asc
        assert scored[0].title == "Alpha Paper"
        assert scored[1].title == "Zebra Paper"

    def test_deterministic_ordering(self):
        """Test P1-8: Same input produces same output order."""
        scorer = PaperScorer()
        papers = [
            Paper(
                paper_id=f"p{i}",
                title=f"Paper {i}",
                abstract="Test abstract.",
                year=2024,
                citations=100,
                source="s2",
            )
            for i in range(5)
        ]

        # Run multiple times
        results = []
        for _ in range(3):
            scored = scorer.score_papers(
                papers.copy(),
                query="test",
                weight_rel=0.6,
                weight_recency=0.2,
                weight_cite=0.2,
            )
            results.append([p.paper_id for p in scored])

        # All runs should produce same order
        assert results[0] == results[1] == results[2]
