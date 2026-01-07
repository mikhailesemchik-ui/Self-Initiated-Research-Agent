"""Paper processing utilities (filtering, deduplication, etc.)."""

from .pipeline import deduplicate_papers, filter_papers_by_year, process_paper_pipeline
from .sanitizer import (
    is_text_clean,
    sanitize_abstract,
    sanitize_text,
    sanitize_title,
    strip_mathml_artifacts,
    strip_xml_tags,
)

__all__ = [
    "deduplicate_papers",
    "filter_papers_by_year",
    "process_paper_pipeline",
    "sanitize_text",
    "sanitize_title",
    "sanitize_abstract",
    "strip_xml_tags",
    "strip_mathml_artifacts",
    "is_text_clean",
]
