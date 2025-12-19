"""
Comprehensive tests for clarifying question generation.

Tests verify that appropriate questions are generated based on search results.
"""

import pytest

from ..clarifier import generate_clarifying_questions


class TestGenerateClarifyingQuestions:
    """Test clarifying question generation."""

    def test_generate_questions_with_papers(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that questions are generated from papers and clusters."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        assert isinstance(questions, list)
        assert len(questions) > 0
        assert len(questions) <= 5  # Max 5 questions

    def test_generate_questions_structure(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that questions have correct structure."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        for q in questions:
            assert "question" in q
            assert "options" in q
            assert "key" in q
            assert isinstance(q["question"], str)
            assert isinstance(q["options"], list)
            assert len(q["options"]) >= 2

    def test_generate_year_range_question(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that year range question is generated."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        # Papers span 2020-2024, should generate year question
        year_questions = [q for q in questions if q["key"] == "year_range"]
        assert len(year_questions) == 1

        year_q = year_questions[0]
        assert "2020" in year_q["question"]
        assert "2024" in year_q["question"]

    def test_generate_topic_focus_question(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that topic focus question is generated."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        # 3 clusters, should generate topic question
        topic_questions = [q for q in questions if q["key"] == "topic_focus"]
        assert len(topic_questions) == 1

        topic_q = topic_questions[0]
        assert "topics" in topic_q["question"].lower() or "topic" in topic_q["question"].lower()
        assert "Deep Learning" in topic_q["options"]
        assert "Machine Learning Theory" in topic_q["options"]

    def test_generate_citation_question(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that citation threshold question is generated."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        # 1 out of 3 papers has 0 citations (33%), should generate citation question
        citation_questions = [q for q in questions if q["key"] == "citation_threshold"]
        assert len(citation_questions) == 1

        cite_q = citation_questions[0]
        assert "citation" in cite_q["question"].lower()

    def test_generate_methodology_question(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that methodology question is generated."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        # Papers mention "empirical", "theoretical", "survey"
        method_questions = [q for q in questions if q["key"] == "methodology_type"]
        assert len(method_questions) == 1

        method_q = method_questions[0]
        assert "Empirical/Experimental" in method_q["options"]
        assert "Theoretical" in method_q["options"]

    def test_generate_source_preference_question(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that source preference question is generated."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        # Papers from both arXiv and S2
        source_questions = [q for q in questions if q["key"] == "source_preference"]
        assert len(source_questions) == 1

        source_q = source_questions[0]
        assert "arXiv" in source_q["question"] or "arxiv" in source_q["question"].lower()
        assert "S2" in source_q["question"] or "Semantic Scholar" in source_q["options"][1]

    def test_generate_questions_with_empty_papers(self, sample_clusters_for_clarification):
        """Test that no questions are generated for empty papers."""
        questions = generate_clarifying_questions(
            [],
            sample_clusters_for_clarification,
            "test query",
        )

        assert questions == []

    def test_generate_questions_limited_to_five(
        self, sample_papers_for_clarification, sample_clusters_for_clarification
    ):
        """Test that at most 5 questions are generated."""
        questions = generate_clarifying_questions(
            sample_papers_for_clarification,
            sample_clusters_for_clarification,
            "test query",
        )

        assert len(questions) <= 5

    def test_year_question_not_generated_for_narrow_range(self):
        """Test that year question is not generated for narrow year range."""
        from ....models.paper import ScoredPaper

        # Papers all from 2023-2024 (narrow range)
        papers = [
            ScoredPaper(
                paper_id="test:1",
                title="Test",
                abstract="Test",
                year=2023,
                citations=0,
                source="arxiv",
                query="test",
                rel_score=0.5,
                recency_score=0.9,
                cite_score=0.0,
                total_score=0.5,
            ),
            ScoredPaper(
                paper_id="test:2",
                title="Test 2",
                abstract="Test",
                year=2024,
                citations=0,
                source="arxiv",
                query="test",
                rel_score=0.5,
                recency_score=0.9,
                cite_score=0.0,
                total_score=0.5,
            ),
        ]

        questions = generate_clarifying_questions(papers, [], "test")

        # Should not generate year question for narrow range (2024-2023 = 1 year)
        year_questions = [q for q in questions if q["key"] == "year_range"]
        assert len(year_questions) == 0
