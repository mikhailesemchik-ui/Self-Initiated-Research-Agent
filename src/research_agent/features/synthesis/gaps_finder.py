"""Identify research gaps from analyzed papers."""

import logging
from collections import Counter
from typing import List

from ...models.paper import ScoredPaper

logger = logging.getLogger(__name__)


def analyze_year_distribution(papers: List[ScoredPaper]) -> dict:
    """
    Analyze year distribution of papers.

    Args:
        papers: List of papers

    Returns:
        dict: Year distribution statistics

    Example:
        >>> papers = [paper2020, paper2021, paper2024]
        >>> dist = analyze_year_distribution(papers)
        >>> print(dist['recent_count'])  # Papers from last 2 years
    """
    years = [p.year for p in papers if p.year is not None]

    if not years:
        return {"recent_count": 0, "old_count": 0, "year_range": "N/A"}

    max_year = max(years)
    min_year = min(years)

    # Recent papers (last 2 years from max)
    recent_threshold = max_year - 2
    recent_count = sum(1 for y in years if y >= recent_threshold)
    old_count = len(years) - recent_count

    return {
        "recent_count": recent_count,
        "old_count": old_count,
        "year_range": f"{min_year}-{max_year}",
        "max_year": max_year,
        "min_year": min_year,
    }


def analyze_citation_distribution(papers: List[ScoredPaper]) -> dict:
    """
    Analyze citation distribution.

    P1-2 fix: Detect when citation data is unavailable.

    Args:
        papers: List of papers

    Returns:
        dict: Citation statistics including availability flag

    Example:
        >>> papers = [highly_cited, low_cited, uncited]
        >>> dist = analyze_citation_distribution(papers)
        >>> print(dist['uncited_count'])
    """
    # P1-2 fix: Check if citation data is actually available
    # Citation data is unavailable when ALL papers have citations=None
    # or when source is arXiv (which doesn't provide citation counts)
    papers_with_citations = [p for p in papers if p.citations is not None]
    papers_with_nonzero_citations = [p for p in papers if p.citations and p.citations > 0]
    arxiv_only = all(p.source == "arxiv" for p in papers)

    # Citation data is considered unavailable if:
    # - All papers have None citations, OR
    # - All papers are from arXiv (which doesn't provide citations)
    citation_data_available = len(papers_with_citations) > 0 and not arxiv_only

    citations = [p.citations or 0 for p in papers]

    uncited_count = sum(1 for c in citations if c == 0)
    low_cited = sum(1 for c in citations if 0 < c < 10)
    high_cited = sum(1 for c in citations if c >= 100)

    return {
        "uncited_count": uncited_count,
        "low_cited_count": low_cited,
        "high_cited_count": high_cited,
        "total_citations": sum(citations),
        "avg_citations": sum(citations) / len(citations) if citations else 0,
        "citation_data_available": citation_data_available,
        "arxiv_only": arxiv_only,
        "papers_with_citations": len(papers_with_nonzero_citations),
    }


def identify_underrepresented_areas(
    papers: List[ScoredPaper], query: str
) -> List[str]:
    """
    Identify underrepresented research areas.

    Uses heuristics based on query and paper content.

    Args:
        papers: List of papers
        query: Original search query

    Returns:
        List[str]: Potential research gaps

    Example:
        >>> papers = [ml_paper1, ml_paper2]
        >>> gaps = identify_underrepresented_areas(papers, "machine learning")
        >>> print(gaps)  # ['Healthcare applications', 'Interpretability']
    """
    gaps = []

    # Analyze abstracts for missing topics
    combined_text = " ".join(f"{p.title} {p.abstract}" for p in papers).lower()

    # Common application domains
    domains = {
        "healthcare": "Healthcare and medical applications",
        "finance": "Financial and economic applications",
        "education": "Educational applications",
        "environment": "Environmental and climate applications",
        "security": "Security and privacy applications",
    }

    for keyword, description in domains.items():
        if keyword not in combined_text and keyword not in query.lower():
            gaps.append(description)

    # Common methodological gaps
    methods = {
        "interpretability": "Model interpretability and explainability",
        "fairness": "Fairness and bias mitigation",
        "robustness": "Robustness and adversarial testing",
        "efficiency": "Computational efficiency and optimization",
        "scalability": "Scalability to large datasets",
    }

    for keyword, description in methods.items():
        if keyword not in combined_text:
            gaps.append(description)

    # Limit to top 5 gaps
    return gaps[:5]


def find_research_gaps(papers: List[ScoredPaper], query: str) -> str:
    """
    Generate markdown report of research gaps.

    Args:
        papers: List of papers
        query: Original search query

    Returns:
        str: Markdown gaps report

    Example:
        >>> papers = [paper1, paper2, paper3]
        >>> gaps = find_research_gaps(papers, "machine learning")
        >>> print(gaps)  # Markdown report with identified gaps
    """
    if not papers:
        return "No papers available for gap analysis."

    logger.info(f"Identifying research gaps for {len(papers)} papers")

    # Analyze distributions
    year_dist = analyze_year_distribution(papers)
    citation_dist = analyze_citation_distribution(papers)

    # Identify underrepresented areas
    underrep_areas = identify_underrepresented_areas(papers, query)

    # Build markdown report
    md_lines = []

    md_lines.append(f"# Research Gaps: {query}\n")
    md_lines.append("\n---\n")

    # Temporal gaps
    md_lines.append("## Temporal Analysis\n")
    md_lines.append(
        f"The literature review covers papers from {year_dist['year_range']}.\n\n"
    )

    if year_dist["old_count"] > year_dist["recent_count"]:
        md_lines.append(
            f"**Gap Identified:** Limited recent research. Only {year_dist['recent_count']} "
            f"papers from the last 2 years, compared to {year_dist['old_count']} older papers. "
            "More recent studies needed to capture latest developments.\n\n"
        )
    elif year_dist["recent_count"] > 0:
        md_lines.append(
            f"**Observation:** {year_dist['recent_count']} recent papers found, "
            "indicating active research in this area.\n\n"
        )

    # Citation gaps
    md_lines.append("## Citation Analysis\n")

    # P1-2 fix: Check if citation data is available before analyzing
    if not citation_dist.get("citation_data_available", True):
        if citation_dist.get("arxiv_only", False):
            md_lines.append(
                "**ℹ️ Note:** Citation data is not available for this search. "
                "All papers are from arXiv, which does not provide citation counts. "
                "To include citation data, ensure OpenAlex or Semantic Scholar results "
                "are also included.\n\n"
            )
        else:
            md_lines.append(
                "**ℹ️ Note:** Citation data is limited or unavailable for this search. "
                "Citation-based analysis has been skipped.\n\n"
            )
    else:
        # Only show citation gaps when data is actually available
        if citation_dist["uncited_count"] > len(papers) * 0.3:
            md_lines.append(
                f"**Gap Identified:** {citation_dist['uncited_count']} papers "
                f"({citation_dist['uncited_count']/len(papers)*100:.1f}%) have no citations, "
                "suggesting either very recent work or underexplored directions.\n\n"
            )

        if citation_dist["high_cited_count"] == 0:
            md_lines.append(
                "**Gap Identified:** No highly-cited papers (100+ citations) found. "
                "This may indicate an emerging or niche research area lacking "
                "foundational landmark studies.\n\n"
            )

    # Underrepresented areas
    md_lines.append("## Underrepresented Research Areas\n")
    if underrep_areas:
        md_lines.append(
            "Based on the analyzed papers, the following areas appear underrepresented:\n\n"
        )
        for i, gap in enumerate(underrep_areas, 1):
            md_lines.append(f"{i}. **{gap}**\n")
        md_lines.append(
            "\nThese gaps represent potential opportunities for future research.\n"
        )
    else:
        md_lines.append("No obvious gaps identified in the current literature.\n")

    # Open questions
    md_lines.append("\n## Open Research Questions\n")
    md_lines.append("Based on the analysis, consider investigating:\n\n")

    # Generate questions based on gaps
    questions = []

    if year_dist["old_count"] > year_dist["recent_count"]:
        questions.append(
            "How have recent advancements (2023-2025) addressed "
            "the challenges identified in earlier work?"
        )

    # P1-2 fix: Only ask citation questions if data is available
    if citation_dist.get("citation_data_available", True) and citation_dist["uncited_count"] > 0:
        questions.append(
            "What novel approaches are being explored in the "
            "recent uncited papers that may not yet be mainstream?"
        )

    for area in underrep_areas[:3]:
        questions.append(f"How can {area.lower()} be integrated into this research?")

    for i, question in enumerate(questions[:5], 1):
        md_lines.append(f"{i}. {question}\n")

    gaps_report = "".join(md_lines)
    logger.info(f"Generated gaps report: {len(gaps_report)} characters")

    return gaps_report


def get_gaps_finder():
    """
    Get gaps finder function.

    Returns:
        Callable: Gaps finder function

    Example:
        >>> finder = get_gaps_finder()
        >>> gaps = finder(papers, "query")
    """
    return find_research_gaps
