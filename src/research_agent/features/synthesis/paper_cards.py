"""Paper Cards format for structured paper context."""

from dataclasses import dataclass
from typing import List, Optional

from ...models.paper import ScoredPaper
from ..processing.sanitizer import sanitize_abstract, sanitize_title


@dataclass
class PaperCard:
    """
    Structured representation of a paper for context and display.

    Paper Cards provide a consistent format for presenting paper information
    that can be used for UI display, LLM context, and verification.

    Attributes:
        paper_id: Unique identifier (e.g., "arxiv:2401.1234")
        title: Paper title
        year: Publication year
        citations: Citation count
        abstract_summary: First 1-2 sentences of abstract
        relevance_score: Normalized relevance score (0-1)
        url: Link to paper
        cluster_label: Assigned topic cluster label (optional)
    """

    paper_id: str
    title: str
    year: Optional[int]
    citations: int
    abstract_summary: str
    relevance_score: float
    url: Optional[str]
    cluster_label: Optional[str] = None

    def to_context_string(self, include_abstract: bool = True) -> str:
        """
        Format paper as context string for LLM or display.

        Args:
            include_abstract: Whether to include abstract summary

        Returns:
            str: Formatted paper string

        Example:
            >>> card = PaperCard(...)
            >>> print(card.to_context_string())
            [P1] "Deep Learning Survey" (2023, 150 citations)
            Summary: This paper surveys deep learning methods...
        """
        parts = [f'[{self.paper_id}] "{self.title}"']

        meta = []
        if self.year:
            meta.append(str(self.year))
        meta.append(f"{self.citations} citations")
        if self.cluster_label:
            meta.append(f"topic: {self.cluster_label}")

        parts.append(f"({', '.join(meta)})")

        if include_abstract and self.abstract_summary:
            parts.append(f"\nSummary: {self.abstract_summary}")

        return " ".join(parts[:2]) + (parts[2] if len(parts) > 2 else "")

    def to_citation_ref(self) -> str:
        """
        Format as inline citation reference.

        Returns:
            str: Markdown citation like [arxiv:2401.1](url)

        Example:
            >>> card = PaperCard(paper_id="arxiv:2401.1", url="https://...", ...)
            >>> card.to_citation_ref()
            '[arxiv:2401.1](https://...)'
        """
        if self.url:
            return f"[{self.paper_id}]({self.url})"
        return f"[{self.paper_id}]"


def extract_abstract_summary(abstract: str, max_sentences: int = 2) -> str:
    """
    Extract first N sentences from abstract.

    Sanitizes the abstract first to remove XML/MathML artifacts.

    Args:
        abstract: Full abstract text
        max_sentences: Maximum number of sentences to extract

    Returns:
        str: First N sentences of abstract (sanitized)

    Example:
        >>> abstract = "This paper studies X. We propose Y. Results show Z."
        >>> extract_abstract_summary(abstract, 2)
        'This paper studies X. We propose Y.'
    """
    if not abstract:
        return ""

    # Sanitize abstract to remove XML/MathML artifacts
    clean_abstract = sanitize_abstract(abstract)
    if not clean_abstract:
        return ""

    sentences = []
    current_sentence = []
    sentence_count = 0

    for char in clean_abstract:
        current_sentence.append(char)
        if char in ".!?" and sentence_count < max_sentences:
            sentence = "".join(current_sentence).strip()
            if len(sentence) > 10:  # Ignore very short fragments
                sentences.append(sentence)
                sentence_count += 1
            current_sentence = []

    if sentence_count == 0 and current_sentence:
        # No sentence endings found, use truncated text
        text = "".join(current_sentence).strip()
        return text[:200] + "..." if len(text) > 200 else text

    return " ".join(sentences)


def create_paper_cards(
    papers: List[ScoredPaper],
    cluster_labels: Optional[dict[str, str]] = None,
    max_papers: Optional[int] = None,
) -> List[PaperCard]:
    """
    Create Paper Cards from scored papers.

    Args:
        papers: List of scored papers
        cluster_labels: Optional mapping of paper_id -> cluster_label
        max_papers: Maximum number of cards to create (None for all)

    Returns:
        List[PaperCard]: List of paper cards

    Example:
        >>> papers = [paper1, paper2]
        >>> cards = create_paper_cards(papers)
        >>> for card in cards:
        ...     print(card.to_context_string())
    """
    if max_papers:
        papers = papers[:max_papers]

    cards = []
    for paper in papers:
        # Sanitize title and extract sanitized abstract summary
        clean_title = sanitize_title(paper.title)
        abstract_summary = extract_abstract_summary(paper.abstract, max_sentences=2)

        cluster_label = None
        if cluster_labels and paper.paper_id in cluster_labels:
            cluster_label = cluster_labels[paper.paper_id]

        card = PaperCard(
            paper_id=paper.paper_id,
            title=clean_title,
            year=paper.year,
            citations=paper.citations or 0,
            abstract_summary=abstract_summary,
            relevance_score=paper.rel_score,
            url=paper.url,
            cluster_label=cluster_label,
        )
        cards.append(card)

    return cards


def format_cards_for_context(
    cards: List[PaperCard],
    include_abstracts: bool = True,
    numbered: bool = True,
) -> str:
    """
    Format paper cards as context block for LLM or display.

    Args:
        cards: List of paper cards
        include_abstracts: Whether to include abstract summaries
        numbered: Whether to number the papers

    Returns:
        str: Formatted context block

    Example:
        >>> cards = create_paper_cards(papers)
        >>> context = format_cards_for_context(cards)
        >>> print(context)
        1. [arxiv:2401.1] "Paper Title" (2023, 50 citations)
           Summary: This paper proposes...
    """
    lines = []
    for i, card in enumerate(cards, 1):
        prefix = f"{i}. " if numbered else "- "
        card_str = card.to_context_string(include_abstract=include_abstracts)

        if include_abstracts:
            # Indent multi-line output
            card_lines = card_str.split("\n")
            lines.append(prefix + card_lines[0])
            for line in card_lines[1:]:
                lines.append("   " + line)
        else:
            lines.append(prefix + card_str)

    return "\n".join(lines)


def get_paper_id_set(cards: List[PaperCard]) -> set[str]:
    """
    Get set of paper IDs from cards for verification.

    Args:
        cards: List of paper cards

    Returns:
        set[str]: Set of paper IDs

    Example:
        >>> cards = create_paper_cards(papers)
        >>> valid_ids = get_paper_id_set(cards)
        >>> "arxiv:2401.1" in valid_ids
        True
    """
    return {card.paper_id for card in cards}
