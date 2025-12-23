"""Markdown export functionality for research reports."""

from pathlib import Path
from typing import List

from ...models.cluster import TopicCluster
from ...models.paper import ScoredPaper


def export_synthesis_to_markdown(
    scored_papers: List[ScoredPaper],
    clusters: List[TopicCluster],
    query: str,
    synthesis: str,
    gaps: str,
    output_path: str,
    year_min: int = None,
    year_max: int = None,
    weight_rel: float = None,
    weight_recency: float = None,
    weight_cite: float = None,
) -> str:
    """
    Export synthesis report to markdown file.

    Args:
        scored_papers: List of scored papers
        clusters: List of topic clusters
        query: Original search query
        synthesis: Synthesis markdown content
        gaps: Research gaps markdown content
        output_path: Path to save markdown file
        year_min: Minimum year filter (P1-11 fix)
        year_max: Maximum year filter (P1-11 fix)
        weight_rel: Relevance weight used (P1-11 fix)
        weight_recency: Recency weight used (P1-11 fix)
        weight_cite: Citation weight used (P1-11 fix)

    Returns:
        Path to created markdown file

    Raises:
        IOError: If file cannot be written
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        # Header
        f.write(f"# Research Report: {query}\n\n")
        f.write(f"**Generated:** {_get_timestamp()}\n\n")
        f.write(f"**Papers Analyzed:** {len(scored_papers)}\n\n")
        f.write(f"**Clusters Found:** {len(clusters)}\n\n")

        # P1-11 fix: Include search and ranking parameters
        if year_min is not None or year_max is not None:
            year_range = f"{year_min or 'any'} - {year_max or 'any'}"
            f.write(f"**Year Range:** {year_range}\n\n")

        if weight_rel is not None:
            f.write(
                f"**Ranking Weights:** Relevance: {weight_rel:.0%}, "
                f"Recency: {weight_recency:.0%}, Citations: {weight_cite:.0%}\n\n"
            )

        f.write("---\n\n")

        # Synthesis section
        f.write("## Synthesis\n\n")
        f.write(synthesis)
        f.write("\n\n---\n\n")

        # Research gaps section
        f.write("## Research Gaps\n\n")
        f.write(gaps)
        f.write("\n\n---\n\n")

        # Top papers section
        f.write("## Top Papers\n\n")
        for i, paper in enumerate(scored_papers[:10], 1):
            f.write(f"### {i}. {paper.title}\n\n")
            f.write(f"**Year:** {paper.year or 'N/A'}\n\n")
            f.write(f"**Citations:** {paper.citations or 0}\n\n")
            f.write(f"**Score:** {paper.total_score:.3f}\n\n")
            f.write(f"**URL:** {paper.url}\n\n")
            f.write(f"**Abstract:** {paper.abstract[:300]}...\n\n")
            f.write("---\n\n")

    return str(path.absolute())


def _get_timestamp() -> str:
    """
    Get formatted timestamp for report.

    Returns:
        ISO formatted timestamp string
    """
    from datetime import datetime

    return datetime.now().isoformat(timespec="seconds")
