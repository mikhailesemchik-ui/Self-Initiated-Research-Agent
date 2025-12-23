"""Paper processing utilities (filtering, deduplication, etc.)."""

from .pipeline import deduplicate_papers, filter_papers_by_year, process_paper_pipeline

__all__ = ["deduplicate_papers", "filter_papers_by_year", "process_paper_pipeline"]
