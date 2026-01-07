"""
Comprehensive tests for cluster label generation.

These tests verify keyword extraction and label generation from paper metadata.
"""

import pytest

from ....models.cluster import TopicCluster
from ..labeler import (
    ACADEMIC_STOP_WORDS,
    BASIC_STOP_WORDS,
    STOP_WORDS,
    XML_ARTIFACT_WORDS,
    calculate_label_distinctiveness,
    ensure_label_distinctiveness,
    extract_keywords,
    generate_cluster_label,
    generate_cluster_label_tfidf,
)


class TestExtractKeywords:
    """Test keyword extraction from text."""

    def test_extract_keywords_from_simple_text(self):
        """Test keyword extraction from simple text."""
        text = "machine learning deep learning neural networks"
        keywords = extract_keywords(text, max_keywords=10)

        # Should extract meaningful keywords
        assert "machine" in keywords
        assert "learning" in keywords
        assert "deep" in keywords
        assert "neural" in keywords
        assert "networks" in keywords

    def test_extract_keywords_filters_stop_words(self):
        """Test that stop words are filtered out."""
        text = "the machine learning is based on the neural networks"
        keywords = extract_keywords(text, max_keywords=10)

        # Stop words should be filtered
        assert "the" not in keywords
        assert "is" not in keywords
        assert "on" not in keywords
        assert "based" not in keywords

        # Meaningful words should remain
        assert "machine" in keywords
        assert "learning" in keywords
        assert "neural" in keywords
        assert "networks" in keywords

    def test_extract_keywords_respects_max_keywords(self):
        """Test that max_keywords limit is respected."""
        text = "machine learning deep learning neural networks artificial intelligence data science"
        keywords = extract_keywords(text, max_keywords=3)

        assert len(keywords) <= 3

    def test_extract_keywords_case_insensitive(self):
        """Test that keyword extraction is case-insensitive."""
        text = "Machine LEARNING Deep learning NEURAL networks"
        keywords = extract_keywords(text, max_keywords=10)

        # All should be lowercase
        assert all(k.islower() for k in keywords)

    def test_extract_keywords_ignores_short_words(self):
        """Test that short words (< 3 chars) are ignored."""
        text = "ml ai is in the machine learning neural networks"
        keywords = extract_keywords(text, max_keywords=10)

        # Short words should not be included
        assert "ml" not in keywords
        assert "ai" not in keywords
        assert "is" not in keywords
        assert "in" not in keywords

    def test_extract_keywords_with_repeated_words(self):
        """Test that most frequent words appear first."""
        text = "learning learning learning machine machine neural"
        keywords = extract_keywords(text, max_keywords=10)

        # "learning" appears 3 times, should be first
        assert keywords[0] == "learning"
        # "machine" appears 2 times, should be second
        assert keywords[1] == "machine"

    def test_extract_keywords_empty_text(self):
        """Test extraction from empty text."""
        keywords = extract_keywords("", max_keywords=10)
        assert keywords == []

    def test_extract_keywords_only_stop_words(self):
        """Test extraction when text has only stop words."""
        text = "the is and are was will be"
        keywords = extract_keywords(text, max_keywords=10)
        assert keywords == []


class TestGenerateClusterLabel:
    """Test cluster label generation."""

    def test_generate_label_from_papers(self, sample_paper_metadata):
        """Test label generation from paper metadata."""
        label = generate_cluster_label(sample_paper_metadata, max_label_words=3)

        # Should generate a label
        assert label is not None
        assert len(label) > 0

        # Should be capitalized
        assert label[0].isupper()

    def test_generate_label_includes_common_terms(self):
        """Test that label includes most common terms."""
        papers = [
            {
                "title": "Deep Learning Methods",
                "abstract": "Deep learning techniques for classification",
            },
            {
                "title": "Deep Learning Applications",
                "abstract": "Deep learning in computer vision",
            },
            {
                "title": "Deep Learning Research",
                "abstract": "Deep learning neural networks",
            },
        ]

        label = generate_cluster_label(papers, max_label_words=3)

        # "deep" and "learning" appear in all papers, should be in label
        assert "Deep" in label or "deep" in label.lower()
        assert "Learning" in label or "learning" in label.lower()

    def test_generate_label_respects_max_words(self):
        """Test that label respects max_label_words limit."""
        papers = [
            {
                "title": "Machine Learning Deep Learning Neural Networks",
                "abstract": "Study of artificial intelligence methods",
            }
        ]

        label = generate_cluster_label(papers, max_label_words=2)

        # Should have at most 2 words
        assert len(label.split()) <= 2

    def test_generate_label_weights_titles_more(self):
        """Test that titles are weighted more than abstracts."""
        papers = [
            {
                "title": "Quantum Computing Methods",
                "abstract": "This study explores machine learning techniques",
            },
        ]

        label = generate_cluster_label(papers, max_label_words=3)

        # Title keywords should appear (titles are weighted 2x)
        # "quantum", "computing", "methods" each appear 2x (title weight)
        # "machine", "learning" each appear 1x (abstract only)
        # So title keywords should dominate
        assert "Quantum" in label or "Computing" in label or "Methods" in label

    def test_generate_label_empty_papers(self):
        """Test label generation with empty papers list."""
        label = generate_cluster_label([], max_label_words=3)
        assert label == "Uncategorized"

    def test_generate_label_papers_without_keywords(self):
        """Test label generation when papers have no extractable keywords."""
        papers = [
            {"title": "The", "abstract": "is and are"},
            {"title": "Was", "abstract": "will be to"},
        ]

        label = generate_cluster_label(papers, max_label_words=3)
        assert label == "Uncategorized"

    def test_generate_label_missing_title_or_abstract(self):
        """Test label generation with missing title or abstract."""
        papers = [
            {"title": "Machine Learning Study"},  # No abstract
            {"abstract": "Deep learning methods"},  # No title
        ]

        label = generate_cluster_label(papers, max_label_words=3)

        # Should still generate a label from available data
        assert label != "Uncategorized"
        assert len(label) > 0

    def test_generate_label_capitalization(self):
        """Test that label words are properly capitalized."""
        papers = [
            {
                "title": "machine learning",
                "abstract": "deep learning",
            }
        ]

        label = generate_cluster_label(papers, max_label_words=3)

        # Each word should be capitalized
        words = label.split()
        for word in words:
            assert word[0].isupper()


class TestStopWords:
    """Test stopword lists coverage."""

    def test_basic_stop_words_contains_common_words(self):
        """Test that basic stopwords include common English words."""
        common_words = {"the", "a", "an", "is", "are", "was", "be", "been", "and", "of"}
        for word in common_words:
            assert word in BASIC_STOP_WORDS

    def test_academic_stop_words_contains_generic_terms(self):
        """Test that academic stopwords include generic academic terms."""
        generic_terms = {"paper", "study", "research", "approach", "method", "model"}
        for term in generic_terms:
            assert term in ACADEMIC_STOP_WORDS

    def test_combined_stop_words_is_union(self):
        """Test that STOP_WORDS is the union of basic, academic, and XML artifacts."""
        assert STOP_WORDS == BASIC_STOP_WORDS | ACADEMIC_STOP_WORDS | XML_ARTIFACT_WORDS

    def test_stop_words_are_lowercase(self):
        """Test that all stopwords are lowercase."""
        for word in STOP_WORDS:
            assert word.islower(), f"Stopword '{word}' is not lowercase"


class TestGenerateClusterLabelTfidf:
    """Tests for TF-IDF based cluster label generation."""

    @pytest.fixture
    def ml_cluster_papers(self):
        """Papers about machine learning."""
        return [
            {
                "title": "BERT for Text Classification",
                "abstract": "We use BERT model for text classification tasks.",
            },
            {
                "title": "BERT Fine-tuning Strategies",
                "abstract": "This paper explores BERT fine-tuning approaches.",
            },
        ]

    @pytest.fixture
    def physics_cluster_papers(self):
        """Papers about physics."""
        return [
            {
                "title": "Quantum Entanglement Experiments",
                "abstract": "We study quantum entanglement in photonic systems.",
            },
            {
                "title": "Quantum Computing Advances",
                "abstract": "Recent advances in quantum computing hardware.",
            },
        ]

    def test_tfidf_returns_label_string(self, ml_cluster_papers, physics_cluster_papers):
        """Test that TF-IDF labeling returns a string."""
        all_papers = ml_cluster_papers + physics_cluster_papers
        label = generate_cluster_label_tfidf(ml_cluster_papers, all_papers)

        assert isinstance(label, str)
        assert len(label) > 0

    def test_tfidf_identifies_distinctive_terms(
        self, ml_cluster_papers, physics_cluster_papers
    ):
        """Test that TF-IDF identifies terms distinctive to the cluster."""
        all_papers = ml_cluster_papers + physics_cluster_papers

        ml_label = generate_cluster_label_tfidf(ml_cluster_papers, all_papers)
        physics_label = generate_cluster_label_tfidf(physics_cluster_papers, all_papers)

        # ML cluster should have BERT-related terms
        assert "Bert" in ml_label or "bert" in ml_label.lower()

        # Physics cluster should have quantum-related terms
        assert "Quantum" in physics_label or "quantum" in physics_label.lower()

    def test_tfidf_respects_max_label_words(self, ml_cluster_papers, physics_cluster_papers):
        """Test that TF-IDF respects max_label_words parameter."""
        all_papers = ml_cluster_papers + physics_cluster_papers
        label = generate_cluster_label_tfidf(
            ml_cluster_papers, all_papers, max_label_words=2
        )

        # Should have at most 2 terms (may be n-grams with spaces)
        terms = label.split()
        # Allow some flexibility for bigrams but should be reasonable
        assert len(terms) <= 4  # 2 bigrams = 4 words max

    def test_tfidf_falls_back_for_single_paper(self):
        """Test fallback when not enough papers for IDF."""
        papers = [{"title": "Machine Learning", "abstract": "A study."}]
        label = generate_cluster_label_tfidf(papers, papers)

        # Should still generate a label via fallback
        assert label != ""
        assert label != "Uncategorized" or len(papers[0]["title"].split()) < 3

    def test_tfidf_empty_cluster_returns_uncategorized(self, physics_cluster_papers):
        """Test that empty cluster returns Uncategorized."""
        label = generate_cluster_label_tfidf([], physics_cluster_papers)
        assert label == "Uncategorized"

    def test_tfidf_filters_academic_stopwords(self):
        """Test that TF-IDF filters out academic generic terms."""
        papers = [
            {
                "title": "A Novel Model Approach for Transformer Classification",
                "abstract": "We propose a new method using transformers.",
            }
        ]
        all_papers = papers + [
            {
                "title": "Different Paper",
                "abstract": "Something else entirely about biology.",
            }
        ]

        label = generate_cluster_label_tfidf(papers, all_papers)

        # Should not include academic generics
        label_lower = label.lower()
        assert "novel" not in label_lower
        assert "propose" not in label_lower
        assert "method" not in label_lower

    def test_tfidf_title_case_output(self, ml_cluster_papers, physics_cluster_papers):
        """Test that TF-IDF output is title-cased."""
        all_papers = ml_cluster_papers + physics_cluster_papers
        label = generate_cluster_label_tfidf(ml_cluster_papers, all_papers)

        # Each word should start with uppercase
        words = label.split()
        for word in words:
            assert word[0].isupper(), f"Word '{word}' is not title-cased"


class TestEnsureLabelDistinctiveness:
    """Tests for label distinctiveness enforcement."""

    def test_unique_labels_unchanged(self):
        """Test that clusters with unique labels are unchanged."""
        clusters = [
            TopicCluster(label="Machine Learning", paper_ids=["p1"], query="q"),
            TopicCluster(label="Deep Learning", paper_ids=["p2"], query="q"),
            TopicCluster(label="Neural Networks", paper_ids=["p3"], query="q"),
        ]

        result = ensure_label_distinctiveness(clusters)

        assert len(result) == 3
        assert result[0].label == "Machine Learning"
        assert result[1].label == "Deep Learning"
        assert result[2].label == "Neural Networks"

    def test_duplicate_labels_get_suffix(self):
        """Test that duplicate labels get numeric suffix."""
        clusters = [
            TopicCluster(label="Deep Learning", paper_ids=["p1"], query="q"),
            TopicCluster(label="Deep Learning", paper_ids=["p2"], query="q"),
            TopicCluster(label="Deep Learning", paper_ids=["p3"], query="q"),
        ]

        result = ensure_label_distinctiveness(clusters)

        assert len(result) == 3
        assert result[0].label == "Deep Learning"
        assert result[1].label == "Deep Learning (2)"
        assert result[2].label == "Deep Learning (3)"

    def test_mixed_unique_and_duplicate(self):
        """Test mix of unique and duplicate labels."""
        clusters = [
            TopicCluster(label="Unique One", paper_ids=["p1"], query="q"),
            TopicCluster(label="Duplicate", paper_ids=["p2"], query="q"),
            TopicCluster(label="Unique Two", paper_ids=["p3"], query="q"),
            TopicCluster(label="Duplicate", paper_ids=["p4"], query="q"),
        ]

        result = ensure_label_distinctiveness(clusters)

        assert result[0].label == "Unique One"
        assert result[1].label == "Duplicate"
        assert result[2].label == "Unique Two"
        assert result[3].label == "Duplicate (2)"

    def test_empty_list_returns_empty(self):
        """Test that empty list returns empty."""
        result = ensure_label_distinctiveness([])
        assert result == []

    def test_single_cluster_unchanged(self):
        """Test that single cluster is unchanged."""
        clusters = [TopicCluster(label="Only One", paper_ids=["p1"], query="q")]
        result = ensure_label_distinctiveness(clusters)

        assert len(result) == 1
        assert result[0].label == "Only One"


class TestCalculateLabelDistinctiveness:
    """Tests for label distinctiveness score calculation."""

    def test_all_unique_returns_one(self):
        """Test that all unique labels return 1.0."""
        clusters = [
            TopicCluster(label="A", paper_ids=["p1"], query="q"),
            TopicCluster(label="B", paper_ids=["p2"], query="q"),
            TopicCluster(label="C", paper_ids=["p3"], query="q"),
        ]

        score = calculate_label_distinctiveness(clusters)
        assert score == 1.0

    def test_all_same_returns_inverse_count(self):
        """Test that all same labels return 1/n."""
        clusters = [
            TopicCluster(label="Same", paper_ids=["p1"], query="q"),
            TopicCluster(label="Same", paper_ids=["p2"], query="q"),
            TopicCluster(label="Same", paper_ids=["p3"], query="q"),
        ]

        score = calculate_label_distinctiveness(clusters)
        assert score == pytest.approx(1 / 3)

    def test_half_unique_returns_half(self):
        """Test that half unique labels return 0.5."""
        clusters = [
            TopicCluster(label="A", paper_ids=["p1"], query="q"),
            TopicCluster(label="A", paper_ids=["p2"], query="q"),
            TopicCluster(label="B", paper_ids=["p3"], query="q"),
            TopicCluster(label="B", paper_ids=["p4"], query="q"),
        ]

        score = calculate_label_distinctiveness(clusters)
        assert score == pytest.approx(0.5)

    def test_empty_list_returns_one(self):
        """Test that empty list returns 1.0."""
        score = calculate_label_distinctiveness([])
        assert score == 1.0

    def test_single_cluster_returns_one(self):
        """Test that single cluster returns 1.0."""
        clusters = [TopicCluster(label="Only", paper_ids=["p1"], query="q")]
        score = calculate_label_distinctiveness(clusters)
        assert score == 1.0
