"""
Comprehensive tests for cluster label generation.

These tests verify keyword extraction and label generation from paper metadata.
"""

import pytest

from ..labeler import extract_keywords, generate_cluster_label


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
