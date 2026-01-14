"""CSV export functionality for research papers."""

import csv
from pathlib import Path
from typing import List

from ...models.paper import Paper, ScoredPaper


def export_papers_to_csv(papers: List[Paper], output_path: str) -> str:
    """
    Export papers to CSV file.

    Args:
        papers: List of papers to export
        output_path: Path to save CSV file

    Returns:
        Path to created CSV file

    Raises:
        IOError: If file cannot be written
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "paper_id",
                "title",
                "abstract",
                "year",
                "citations",
                "url",
                "source",
            ],
        )
        writer.writeheader()

        for paper in papers:
            writer.writerow(
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "abstract": paper.abstract,
                    "year": paper.year or "",
                    "citations": paper.citations or 0,
                    "url": paper.url,
                    "source": paper.source,
                }
            )

    return str(path.absolute())


def export_scored_papers_to_csv(
    scored_papers: List[ScoredPaper],
    output_path: str,
    query: str = None,
    year_min: int = None,
    year_max: int = None,
    weight_rel: float = None,
    weight_recency: float = None,
    weight_cite: float = None,
) -> str:
    """
    Export scored papers to CSV file with ranking scores.

    Args:
        scored_papers: List of scored papers to export
        output_path: Path to save CSV file
        query: Original search query (P1-11 fix)
        year_min: Minimum year filter (P1-11 fix)
        year_max: Maximum year filter (P1-11 fix)
        weight_rel: Relevance weight used (P1-11 fix)
        weight_recency: Recency weight used (P1-11 fix)
        weight_cite: Citation weight used (P1-11 fix)

    Returns:
        Path to created CSV file

    Raises:
        IOError: If file cannot be written
    """
    from datetime import datetime

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        # P1-11 fix: Write metadata header as comments
        f.write(f"# Research Papers Export - {datetime.now().isoformat(timespec='seconds')}\n")
        if query:
            f.write(f"# Query: {query}\n")
        if year_min is not None or year_max is not None:
            f.write(f"# Year Range: {year_min or 'any'} - {year_max or 'any'}\n")
        if weight_rel is not None:
            f.write(
                f"# Ranking Weights: Relevance={weight_rel:.0%}, "
                f"Recency={weight_recency:.0%}, Citations={weight_cite:.0%}\n"
            )
        f.write(f"# Total Papers: {len(scored_papers)}\n")

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "paper_id",
                "title",
                "year",
                "citations",
                "total_score",
                "relevance_score",
                "recency_score",
                "citation_score",
                "url",
                "source",
            ],
        )
        writer.writeheader()

        for rank, paper in enumerate(scored_papers, 1):
            writer.writerow(
                {
                    "rank": rank,
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "year": paper.year or "",
                    "citations": paper.citations or 0,
                    "total_score": f"{paper.total_score:.3f}",
                    "relevance_score": f"{paper.rel_score:.3f}",
                    "recency_score": f"{paper.recency_score:.3f}",
                    "citation_score": f"{paper.cite_score:.3f}",
                    "url": paper.url,
                    "source": paper.source,
                }
            )

    return str(path.absolute())
