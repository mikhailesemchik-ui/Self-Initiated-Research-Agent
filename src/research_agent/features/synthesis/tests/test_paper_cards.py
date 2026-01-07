"""Tests for Paper Cards format."""

import pytest

from ..paper_cards import (
    PaperCard,
    create_paper_cards,
    extract_abstract_summary,
    format_cards_for_context,
    get_paper_id_set,
)


class TestExtractAbstractSummary:
    """Tests for abstract summary extraction."""

    def test_extract_first_sentence(self):
        """Test extracting first sentence."""
        abstract = "This paper studies X. We propose Y. Results show Z."
        summary = extract_abstract_summary(abstract, max_sentences=1)
        assert summary == "This paper studies X."

    def test_extract_two_sentences(self):
        """Test extracting first two sentences."""
        abstract = "This paper studies X. We propose Y. Results show Z."
        summary = extract_abstract_summary(abstract, max_sentences=2)
        assert summary == "This paper studies X. We propose Y."

    def test_handles_question_marks(self):
        """Test handling sentences ending with question marks."""
        abstract = "Can we improve accuracy? Yes, with our method."
        summary = extract_abstract_summary(abstract, max_sentences=1)
        assert summary == "Can we improve accuracy?"

    def test_handles_exclamation_marks(self):
        """Test handling sentences ending with exclamation marks."""
        abstract = "Great results achieved! Our method works well."
        summary = extract_abstract_summary(abstract, max_sentences=1)
        assert summary == "Great results achieved!"

    def test_truncates_long_text_without_sentence_ending(self):
        """Test truncation when no sentence ending found."""
        abstract = "A" * 300  # No sentence ending
        summary = extract_abstract_summary(abstract, max_sentences=1)
        assert len(summary) <= 203  # 200 + "..."
        assert summary.endswith("...")

    def test_empty_abstract(self):
        """Test handling empty abstract."""
        summary = extract_abstract_summary("", max_sentences=2)
        assert summary == ""

    def test_ignores_short_fragments(self):
        """Test that very short fragments are ignored."""
        abstract = "A. B. This is the real sentence."
        summary = extract_abstract_summary(abstract, max_sentences=1)
        assert summary == "This is the real sentence."


class TestPaperCard:
    """Tests for PaperCard dataclass."""

    @pytest.fixture
    def sample_card(self):
        """Create a sample paper card."""
        return PaperCard(
            paper_id="arxiv:2024.001",
            title="Deep Learning Methods",
            year=2024,
            citations=50,
            abstract_summary="This paper presents deep learning methods.",
            relevance_score=0.95,
            url="https://arxiv.org/abs/2024.001",
            cluster_label="ML Methods",
        )

    def test_to_context_string_with_abstract(self, sample_card):
        """Test context string generation with abstract."""
        ctx = sample_card.to_context_string(include_abstract=True)

        assert "[arxiv:2024.001]" in ctx
        assert "Deep Learning Methods" in ctx
        assert "2024" in ctx
        assert "50 citations" in ctx
        assert "Summary:" in ctx
        assert "This paper presents" in ctx

    def test_to_context_string_without_abstract(self, sample_card):
        """Test context string generation without abstract."""
        ctx = sample_card.to_context_string(include_abstract=False)

        assert "[arxiv:2024.001]" in ctx
        assert "Deep Learning Methods" in ctx
        assert "Summary:" not in ctx

    def test_to_context_string_includes_cluster_label(self, sample_card):
        """Test that cluster label is included in context."""
        ctx = sample_card.to_context_string()
        assert "topic: ML Methods" in ctx

    def test_to_citation_ref_with_url(self, sample_card):
        """Test citation reference with URL."""
        ref = sample_card.to_citation_ref()
        assert ref == "[arxiv:2024.001](https://arxiv.org/abs/2024.001)"

    def test_to_citation_ref_without_url(self):
        """Test citation reference without URL."""
        card = PaperCard(
            paper_id="arxiv:2024.001",
            title="Test",
            year=2024,
            citations=0,
            abstract_summary="Test.",
            relevance_score=0.5,
            url=None,
        )
        ref = card.to_citation_ref()
        assert ref == "[arxiv:2024.001]"


class TestCreatePaperCards:
    """Tests for paper cards creation."""

    def test_creates_cards_from_papers(self, sample_scored_papers):
        """Test creating paper cards from scored papers."""
        cards = create_paper_cards(sample_scored_papers)

        assert len(cards) == len(sample_scored_papers)
        assert cards[0].paper_id == "arxiv:2024.001"
        assert cards[0].title == "Deep Learning for Image Classification"
        assert cards[0].year == 2024

    def test_respects_max_papers(self, sample_scored_papers):
        """Test that max_papers limit is respected."""
        cards = create_paper_cards(sample_scored_papers, max_papers=2)
        assert len(cards) == 2

    def test_includes_cluster_labels(self, sample_scored_papers):
        """Test that cluster labels are included when provided."""
        cluster_labels = {"arxiv:2024.001": "Deep Learning"}
        cards = create_paper_cards(sample_scored_papers, cluster_labels=cluster_labels)

        assert cards[0].cluster_label == "Deep Learning"
        assert cards[1].cluster_label is None

    def test_extracts_abstract_summary(self, sample_scored_papers):
        """Test that abstract summary is extracted."""
        cards = create_paper_cards(sample_scored_papers)

        # First paper's abstract starts with "This paper presents..."
        assert "This paper presents" in cards[0].abstract_summary


class TestFormatCardsForContext:
    """Tests for context formatting."""

    def test_formats_numbered_list(self, sample_scored_papers):
        """Test numbered list formatting."""
        cards = create_paper_cards(sample_scored_papers[:2])
        context = format_cards_for_context(cards, numbered=True)

        assert "1." in context
        assert "2." in context
        assert "[arxiv:2024.001]" in context

    def test_formats_bullet_list(self, sample_scored_papers):
        """Test bullet list formatting."""
        cards = create_paper_cards(sample_scored_papers[:2])
        context = format_cards_for_context(cards, numbered=False)

        assert "- [" in context
        assert "1." not in context

    def test_includes_abstracts(self, sample_scored_papers):
        """Test that abstracts are included by default."""
        cards = create_paper_cards(sample_scored_papers[:1])
        context = format_cards_for_context(cards, include_abstracts=True)

        assert "Summary:" in context

    def test_excludes_abstracts_when_disabled(self, sample_scored_papers):
        """Test that abstracts can be excluded."""
        cards = create_paper_cards(sample_scored_papers[:1])
        context = format_cards_for_context(cards, include_abstracts=False)

        assert "Summary:" not in context


class TestGetPaperIdSet:
    """Tests for paper ID set extraction."""

    def test_returns_set_of_ids(self, sample_scored_papers):
        """Test that set of paper IDs is returned."""
        cards = create_paper_cards(sample_scored_papers)
        id_set = get_paper_id_set(cards)

        assert isinstance(id_set, set)
        assert "arxiv:2024.001" in id_set
        assert "s2:abc123" in id_set
        assert len(id_set) == len(sample_scored_papers)

    def test_empty_cards_returns_empty_set(self):
        """Test that empty cards list returns empty set."""
        id_set = get_paper_id_set([])
        assert id_set == set()
