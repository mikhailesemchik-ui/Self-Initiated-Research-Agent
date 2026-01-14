"""Citation verification to ensure all citations reference valid papers."""

import re
from dataclasses import dataclass
from typing import List, Set, Tuple

from .paper_cards import PaperCard


@dataclass
class VerificationResult:
    """
    Result of citation verification.

    Attributes:
        is_valid: Whether all citations are valid
        valid_citations: Set of paper IDs that were correctly cited
        invalid_citations: Set of paper IDs that were cited but don't exist
        missing_citations: Set of paper IDs that should have been cited
        fixed_text: Text with invalid citations removed (if any)
    """

    is_valid: bool
    valid_citations: Set[str]
    invalid_citations: Set[str]
    missing_citations: Set[str]
    fixed_text: str


def extract_citations_from_text(text: str) -> Set[str]:
    """
    Extract paper IDs from markdown citation links.

    Matches patterns like [arxiv:2401.1234](url) or [s2:abc123]

    Args:
        text: Markdown text with citations

    Returns:
        Set[str]: Set of extracted paper IDs

    Example:
        >>> text = "As shown in [arxiv:2401.1](https://...) and [s2:abc]..."
        >>> extract_citations_from_text(text)
        {'arxiv:2401.1', 's2:abc'}
    """
    # Match [paper_id](url) or [paper_id]
    pattern = r"\[([a-zA-Z0-9:._-]+)\](?:\([^)]*\))?"

    matches = re.findall(pattern, text)

    # Filter to only paper ID patterns (contain : like arxiv: or s2:)
    paper_ids = {m for m in matches if ":" in m and not m.startswith("http")}

    return paper_ids


def verify_citations(
    text: str,
    valid_paper_ids: Set[str],
) -> VerificationResult:
    """
    Verify that all citations in text reference valid papers.

    Args:
        text: Markdown text with citations
        valid_paper_ids: Set of valid paper IDs

    Returns:
        VerificationResult: Verification result with details

    Example:
        >>> text = "See [arxiv:2401.1](url) and [fake:999](url)"
        >>> valid_ids = {"arxiv:2401.1", "arxiv:2401.2"}
        >>> result = verify_citations(text, valid_ids)
        >>> result.is_valid
        False
        >>> result.invalid_citations
        {'fake:999'}
    """
    cited_ids = extract_citations_from_text(text)

    valid_citations = cited_ids & valid_paper_ids
    invalid_citations = cited_ids - valid_paper_ids
    missing_citations: set[str] = set()  # Could be populated based on rules

    is_valid = len(invalid_citations) == 0

    # Create fixed text by removing invalid citations
    fixed_text = text
    if invalid_citations:
        for invalid_id in invalid_citations:
            # Remove [invalid_id](url) or [invalid_id]
            pattern = rf"\[{re.escape(invalid_id)}\](?:\([^)]*\))?"
            fixed_text = re.sub(pattern, "", fixed_text)
            # Clean up any resulting double spaces
            fixed_text = re.sub(r"  +", " ", fixed_text)

    return VerificationResult(
        is_valid=is_valid,
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        missing_citations=missing_citations,
        fixed_text=fixed_text.strip(),
    )


def verify_synthesis_citations(
    synthesis: str,
    paper_cards: List[PaperCard],
) -> VerificationResult:
    """
    Verify all citations in a synthesis report.

    Args:
        synthesis: Generated synthesis markdown
        paper_cards: List of paper cards used for synthesis

    Returns:
        VerificationResult: Verification result

    Example:
        >>> synthesis = generate_synthesis(papers, clusters, query)
        >>> cards = create_paper_cards(papers)
        >>> result = verify_synthesis_citations(synthesis, cards)
        >>> if not result.is_valid:
        ...     print(f"Invalid citations: {result.invalid_citations}")
    """
    valid_paper_ids = {card.paper_id for card in paper_cards}
    return verify_citations(synthesis, valid_paper_ids)


def get_citation_coverage(
    text: str,
    paper_cards: List[PaperCard],
) -> Tuple[float, int, int]:
    """
    Calculate what percentage of papers are cited in text.

    Args:
        text: Markdown text with citations
        paper_cards: List of all available paper cards

    Returns:
        Tuple[float, int, int]: (coverage_ratio, cited_count, total_count)

    Example:
        >>> coverage, cited, total = get_citation_coverage(text, cards)
        >>> print(f"{cited}/{total} papers cited ({coverage:.1%})")
        '10/20 papers cited (50.0%)'
    """
    valid_paper_ids = {card.paper_id for card in paper_cards}
    cited_ids = extract_citations_from_text(text)
    valid_cited = cited_ids & valid_paper_ids

    total = len(paper_cards)
    cited = len(valid_cited)
    coverage = cited / total if total > 0 else 0.0

    return (coverage, cited, total)
