"""Research synthesis and gaps identification."""

from .gaps_finder import find_research_gaps, get_gaps_finder
from .generator import generate_synthesis, get_synthesis_generator
from .paper_cards import (
    PaperCard,
    create_paper_cards,
    extract_abstract_summary,
    format_cards_for_context,
    get_paper_id_set,
)
from .verifier import (
    VerificationResult,
    extract_citations_from_text,
    get_citation_coverage,
    verify_citations,
    verify_synthesis_citations,
)

__all__ = [
    # Generator
    "generate_synthesis",
    "get_synthesis_generator",
    # Gaps finder
    "find_research_gaps",
    "get_gaps_finder",
    # Paper Cards
    "PaperCard",
    "create_paper_cards",
    "extract_abstract_summary",
    "format_cards_for_context",
    "get_paper_id_set",
    # Verifier
    "VerificationResult",
    "extract_citations_from_text",
    "verify_citations",
    "verify_synthesis_citations",
    "get_citation_coverage",
]
