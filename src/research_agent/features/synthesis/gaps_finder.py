"""Identify research gaps from analyzed papers."""

import logging
from typing import Dict, List, Optional

from ...models.cluster import TopicCluster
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


def identify_underrepresented_areas(papers: List[ScoredPaper], query: str) -> List[str]:
    """
    Identify underrepresented research areas.

    Uses heuristics based on query and paper content.
    Query-aware: skips application domain suggestions for pure math/theory queries.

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
    query_lower = query.lower()

    # Detect if query is about pure math/theory (skip application domains)
    math_theory_keywords = {
        "theorem",
        "proof",
        "theory",
        "measure",
        "algebra",
        "topology",
        "analysis",
        "manifold",
        "equation",
        "geometry",
        "calculus",
        "differential",
        "integral",
        "convergence",
        "metric",
        "space",
    }
    is_pure_math_query = any(kw in query_lower for kw in math_theory_keywords)

    # Common application domains - only suggest for applied topics
    if not is_pure_math_query:
        domains = {
            "healthcare": "Healthcare and medical applications",
            "finance": "Financial and economic applications",
            "education": "Educational applications",
            "environment": "Environmental and climate applications",
            "security": "Security and privacy applications",
        }

        for keyword, description in domains.items():
            if keyword not in combined_text and keyword not in query_lower:
                gaps.append(description)

    # Common methodological gaps - only for applied/ML topics
    if not is_pure_math_query:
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


def analyze_cluster_balance(
    papers: List[ScoredPaper],
    clusters: List[TopicCluster],
) -> Dict[str, dict]:
    """
    Analyze balance across clusters to identify over/underrepresented topics.

    Args:
        papers: List of papers
        clusters: List of topic clusters

    Returns:
        Dict with cluster analysis including size ratios and gaps

    Example:
        >>> analysis = analyze_cluster_balance(papers, clusters)
        >>> print(analysis['imbalanced_clusters'])
    """
    if not clusters:
        return {"imbalanced_clusters": [], "cluster_stats": []}

    total_papers = len(papers)
    expected_per_cluster = total_papers / len(clusters) if clusters else 0

    cluster_stats = []
    imbalanced = []

    for cluster in clusters:
        size = len(cluster.paper_ids)
        ratio = size / expected_per_cluster if expected_per_cluster > 0 else 0

        stat = {
            "label": cluster.label,
            "size": size,
            "ratio": ratio,
            "is_small": ratio < 0.5,  # Less than half expected
            "is_large": ratio > 2.0,  # More than double expected
        }
        cluster_stats.append(stat)

        if stat["is_small"]:
            imbalanced.append(
                {
                    "label": cluster.label,
                    "type": "underrepresented",
                    "size": size,
                    "message": f"'{cluster.label}' has only {size} papers (expected ~{expected_per_cluster:.0f})",
                }
            )
        elif stat["is_large"]:
            imbalanced.append(
                {
                    "label": cluster.label,
                    "type": "overrepresented",
                    "size": size,
                    "message": f"'{cluster.label}' dominates with {size} papers",
                }
            )

    return {
        "cluster_stats": cluster_stats,
        "imbalanced_clusters": imbalanced,
        "total_clusters": len(clusters),
        "avg_cluster_size": expected_per_cluster,
    }


def analyze_cluster_recency(
    papers: List[ScoredPaper],
    clusters: List[TopicCluster],
) -> List[Dict]:
    """
    Identify clusters with outdated papers that need fresh research.

    Args:
        papers: List of papers
        clusters: List of topic clusters

    Returns:
        List of clusters that are predominantly old

    Example:
        >>> stale = analyze_cluster_recency(papers, clusters)
        >>> for c in stale:
        ...     print(f"{c['label']} needs recent research")
    """
    paper_lookup = {p.paper_id: p for p in papers}
    stale_clusters = []

    for cluster in clusters:
        cluster_papers = [paper_lookup[pid] for pid in cluster.paper_ids if pid in paper_lookup]
        if not cluster_papers:
            continue

        years = [p.year for p in cluster_papers if p.year]
        if not years:
            continue

        max_year = max(years)
        avg_year = sum(years) / len(years)

        # Consider stale if average year is more than 3 years old
        # and no papers from last 2 years
        recent_count = sum(1 for y in years if y >= max_year - 1)

        if avg_year < max(years) - 2 and recent_count == 0:
            stale_clusters.append(
                {
                    "label": cluster.label,
                    "avg_year": avg_year,
                    "paper_count": len(cluster_papers),
                    "recent_count": recent_count,
                    "message": f"'{cluster.label}' lacks recent research (avg year: {avg_year:.0f})",
                }
            )

    return stale_clusters


def analyze_methodology_gaps_by_cluster(
    papers: List[ScoredPaper],
    clusters: List[TopicCluster],
) -> List[Dict]:
    """
    Identify methodology gaps within specific clusters.

    Args:
        papers: List of papers
        clusters: List of topic clusters

    Returns:
        List of methodology gaps per cluster

    Example:
        >>> gaps = analyze_methodology_gaps_by_cluster(papers, clusters)
        >>> print(gaps[0]['missing_methods'])
    """
    paper_lookup = {p.paper_id: p for p in papers}

    # Key methodologies to check
    methods = {
        "empirical": ["experiment", "empirical", "evaluation", "benchmark"],
        "theoretical": ["theorem", "proof", "analysis", "theoretical"],
        "survey": ["survey", "review", "overview", "systematic"],
        "application": ["application", "case study", "real-world", "deployment"],
    }

    cluster_gaps = []

    for cluster in clusters:
        cluster_papers = [paper_lookup[pid] for pid in cluster.paper_ids if pid in paper_lookup]
        if len(cluster_papers) < 2:
            continue

        combined_text = " ".join(f"{p.title} {p.abstract}" for p in cluster_papers).lower()

        present = []
        missing = []

        for method_type, keywords in methods.items():
            if any(kw in combined_text for kw in keywords):
                present.append(method_type)
            else:
                missing.append(method_type)

        if missing:
            cluster_gaps.append(
                {
                    "label": cluster.label,
                    "present_methods": present,
                    "missing_methods": missing,
                    "paper_count": len(cluster_papers),
                }
            )

    return cluster_gaps


def find_research_gaps(
    papers: List[ScoredPaper],
    query: str,
    clusters: Optional[List[TopicCluster]] = None,
) -> str:
    """
    Generate markdown report of research gaps.

    Args:
        papers: List of papers
        query: Original search query
        clusters: Optional list of topic clusters for cluster-aware analysis

    Returns:
        str: Markdown gaps report

    Example:
        >>> papers = [paper1, paper2, paper3]
        >>> clusters = [cluster1, cluster2]
        >>> gaps = find_research_gaps(papers, "machine learning", clusters)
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
    md_lines.append(f"The literature review covers papers from {year_dist['year_range']}.\n\n")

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
        citation_gap_found = False

        if citation_dist["uncited_count"] > len(papers) * 0.3:
            md_lines.append(
                f"**Gap Identified:** {citation_dist['uncited_count']} papers "
                f"({citation_dist['uncited_count'] / len(papers) * 100:.1f}%) have no citations, "
                "suggesting either very recent work or underexplored directions.\n\n"
            )
            citation_gap_found = True

        if citation_dist["high_cited_count"] == 0:
            md_lines.append(
                "**Gap Identified:** No highly-cited papers (100+ citations) found. "
                "This may indicate an emerging or niche research area lacking "
                "foundational landmark studies.\n\n"
            )
            citation_gap_found = True

        # Ensure section always has content
        if not citation_gap_found:
            md_lines.append(
                "No significant citation gaps identified. "
                "The literature includes both recent and well-cited papers.\n\n"
            )

    # Underrepresented areas
    md_lines.append("## Underrepresented Research Areas\n")
    if underrep_areas:
        md_lines.append(
            "Based on the analyzed papers, the following areas appear underrepresented:\n\n"
        )
        for i, gap in enumerate(underrep_areas, 1):
            md_lines.append(f"{i}. **{gap}**\n")
        md_lines.append("\nThese gaps represent potential opportunities for future research.\n")
    else:
        md_lines.append("No obvious gaps identified in the current literature.\n")

    # Cluster-aware analysis (if clusters provided)
    if clusters and len(clusters) >= 2:
        md_lines.append("\n## Topic Cluster Analysis\n")

        # Cluster balance analysis
        balance = analyze_cluster_balance(papers, clusters)
        if balance["imbalanced_clusters"]:
            md_lines.append("### Cluster Balance\n")
            for imb in balance["imbalanced_clusters"]:
                if imb["type"] == "underrepresented":
                    md_lines.append(
                        f"- **Gap:** {imb['message']} - this topic may need more research.\n"
                    )
                else:
                    md_lines.append(
                        f"- **Observation:** {imb['message']} - consider diversifying.\n"
                    )
            md_lines.append("\n")

        # Stale clusters analysis
        stale = analyze_cluster_recency(papers, clusters)
        if stale:
            md_lines.append("### Topics Needing Fresh Research\n")
            for s in stale:
                md_lines.append(f"- **{s['label']}:** {s['message']}\n")
            md_lines.append("\n")

        # Methodology gaps per cluster
        method_gaps = analyze_methodology_gaps_by_cluster(papers, clusters)
        if method_gaps:
            md_lines.append("### Methodology Gaps by Topic\n")
            for mg in method_gaps[:3]:  # Top 3
                missing = ", ".join(mg["missing_methods"])
                md_lines.append(
                    f"- **{mg['label']}** ({mg['paper_count']} papers): Missing {missing} studies\n"
                )
            md_lines.append("\n")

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

    # Fallback questions when no specific gaps identified
    # Ensures section always has content
    if not questions:
        questions.append(f"What are the current frontiers and open problems in {query}?")
        questions.append(
            "How do the identified methodologies compare in terms of "
            "theoretical foundations and practical applicability?"
        )
        # Add cluster-based question if clusters available
        if clusters and len(clusters) >= 2:
            cluster_labels = [c.label for c in clusters[:2]]
            questions.append(
                f"What are the potential connections between "
                f"'{cluster_labels[0]}' and '{cluster_labels[1]}'?"
            )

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
