"""Paper processing pipeline with deduplication and filtering."""

import logging
import re
from difflib import SequenceMatcher
from typing import List, Optional, Set, Union

from ...models.paper import Paper, ScoredPaper

logger = logging.getLogger(__name__)


def normalize_title(title: str) -> str:
    """
    Normalize paper title for comparison.

    Removes special characters, extra whitespace, and converts to lowercase.

    Args:
        title: Paper title

    Returns:
        str: Normalized title

    Example:
        >>> normalize_title("Deep Learning: A Survey")
        "deep learning a survey"
    """
    # Convert to lowercase
    title = title.lower()

    # Remove special characters except spaces
    title = re.sub(r"[^a-z0-9\s]", "", title)

    # Remove extra whitespace
    title = " ".join(title.split())

    return title


def titles_are_similar(title1: str, title2: str, threshold: float = 0.95) -> bool:
    """
    Check if two titles are similar using fuzzy matching.

    Uses SequenceMatcher for fuzzy string comparison.

    Args:
        title1: First title
        title2: Second title
        threshold: Similarity threshold (0.0 to 1.0, default: 0.95)

    Returns:
        bool: True if titles are similar above threshold

    Example:
        >>> titles_are_similar("Deep Learning", "Deep learning")
        True
        >>> titles_are_similar("Deep Learning", "Machine Learning")
        False
    """
    norm1 = normalize_title(title1)
    norm2 = normalize_title(title2)

    ratio = SequenceMatcher(None, norm1, norm2).ratio()

    return ratio >= threshold


def extract_doi(paper: Paper) -> Optional[str]:
    """
    Extract DOI from paper metadata or URL.

    Checks paper_id for DOI format or extracts from URL.

    Args:
        paper: Paper object

    Returns:
        Optional[str]: DOI if found, None otherwise

    Example:
        >>> paper = Paper(paper_id="10.1234/example", ...)
        >>> extract_doi(paper)
        "10.1234/example"
    """
    # Check if paper_id is a DOI (format: 10.xxxx/...)
    if paper.paper_id and paper.paper_id.startswith("10."):
        return paper.paper_id

    # Try to extract from URL
    if paper.url:
        # Common DOI patterns in URLs
        doi_match = re.search(r"10\.\d{4,}/[^\s]+", paper.url)
        if doi_match:
            return doi_match.group(0)

    return None


def deduplicate_papers(papers: List[Paper]) -> List[Paper]:
    """
    Deduplicate papers by DOI or fuzzy title matching.

    Strategy:
    1. First pass: Deduplicate by DOI (exact match)
    2. Second pass: Deduplicate by normalized title + year (fuzzy match ≥ 0.95)
    3. Prefer S2 papers over arXiv (S2 has citations data)

    Args:
        papers: List of papers (may contain duplicates)

    Returns:
        List[Paper]: Deduplicated list

    Example:
        >>> arxiv_paper = Paper(paper_id="arxiv:2401.12345", title="Deep Learning", ...)
        >>> s2_paper = Paper(paper_id="s2:abc123", title="Deep Learning", ...)
        >>> deduped = deduplicate_papers([arxiv_paper, s2_paper])
        >>> len(deduped)
        1
        >>> deduped[0].source
        "s2"
    """
    if not papers:
        return []

    logger.info(f"Deduplicating {len(papers)} papers...")

    # Track seen DOIs and title+year combinations
    seen_dois: Set[str] = set()
    seen_titles: Set[str] = set()
    deduplicated: List[Paper] = []

    # Sort to prefer S2 papers (process S2 first so they're kept over arXiv)
    sorted_papers = sorted(papers, key=lambda p: (p.source != "s2", p.source))

    for paper in sorted_papers:
        is_duplicate = False

        # Check DOI-based deduplication
        doi = extract_doi(paper)
        if doi and doi in seen_dois:
            logger.debug(f"Duplicate DOI found: {doi} - skipping paper: {paper.title[:50]}")
            is_duplicate = True
        elif doi:
            seen_dois.add(doi)

        # Check title-based deduplication
        if not is_duplicate:
            # Create a unique key from normalized title + year
            title_key = f"{normalize_title(paper.title)}:{paper.year}"

            # Check against seen titles using fuzzy matching
            for seen_key in seen_titles:
                seen_title, seen_year = seen_key.rsplit(":", 1)
                if seen_year == str(paper.year) and titles_are_similar(
                    paper.title, seen_title, threshold=0.95
                ):
                    logger.debug(
                        f"Duplicate title found: {paper.title[:50]} - skipping"
                    )
                    is_duplicate = True
                    break

            if not is_duplicate:
                seen_titles.add(title_key)

        # Add if not duplicate
        if not is_duplicate:
            deduplicated.append(paper)

    logger.info(
        f"Deduplication complete: {len(papers)} → {len(deduplicated)} papers "
        f"({len(papers) - len(deduplicated)} duplicates removed)"
    )

    return deduplicated


def deduplicate_scored_papers(
    papers: List[ScoredPaper],
    threshold: float = 0.90,
) -> List[ScoredPaper]:
    """
    Deduplicate ScoredPaper objects by fuzzy title matching.

    Used after scoring to remove duplicate papers that may have different
    source IDs (e.g., preprint vs published version).

    Strategy:
    1. Deduplicate by normalized title + year (fuzzy match)
    2. Keep the paper with higher total_score

    Args:
        papers: List of scored papers (may contain duplicates)
        threshold: Similarity threshold (default: 0.90 - slightly lower than
                   Paper dedup to catch more variants)

    Returns:
        List[ScoredPaper]: Deduplicated list

    Example:
        >>> preprint = ScoredPaper(title="Review: Climate and Topology", ...)
        >>> published = ScoredPaper(title="Review Article: Climate and Topology", ...)
        >>> deduped = deduplicate_scored_papers([preprint, published])
        >>> len(deduped)
        1
    """
    if not papers:
        return []

    logger.info(f"Deduplicating {len(papers)} scored papers...")

    # Group papers by normalized title for faster comparison
    seen_titles: dict[str, ScoredPaper] = {}
    deduplicated: List[ScoredPaper] = []

    for paper in papers:
        norm_title = normalize_title(paper.title)
        title_key = f"{norm_title}:{paper.year}"

        # Check for similar titles
        is_duplicate = False
        duplicate_key = None

        for seen_key, seen_paper in seen_titles.items():
            seen_norm, seen_year = seen_key.rsplit(":", 1)

            # Same year and similar title
            if seen_year == str(paper.year) and titles_are_similar(
                paper.title, seen_paper.title, threshold=threshold
            ):
                is_duplicate = True
                duplicate_key = seen_key
                # Keep the one with higher score
                if paper.total_score > seen_paper.total_score:
                    # Replace with higher-scored paper
                    seen_titles[seen_key] = paper
                    logger.debug(
                        f"Duplicate found: '{paper.title[:40]}...' "
                        f"(keeping higher score: {paper.total_score:.3f})"
                    )
                else:
                    logger.debug(
                        f"Duplicate found: '{paper.title[:40]}...' "
                        f"(keeping existing: {seen_paper.total_score:.3f})"
                    )
                break

        if not is_duplicate:
            seen_titles[title_key] = paper

    # Build final list from seen_titles values
    deduplicated = list(seen_titles.values())

    logger.info(
        f"ScoredPaper deduplication: {len(papers)} → {len(deduplicated)} "
        f"({len(papers) - len(deduplicated)} duplicates removed)"
    )

    return deduplicated


def filter_papers_by_year(
    papers: List[Paper],
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
) -> List[Paper]:
    """
    Filter papers by year range.

    Papers with missing year are excluded if year filter is specified.

    Args:
        papers: List of papers to filter
        year_min: Minimum year (inclusive), None = no lower bound
        year_max: Maximum year (inclusive), None = no upper bound

    Returns:
        List[Paper]: Filtered papers

    Example:
        >>> papers = [
        ...     Paper(year=2020, ...),
        ...     Paper(year=2023, ...),
        ...     Paper(year=2025, ...)
        ... ]
        >>> filtered = filter_papers_by_year(papers, year_min=2023, year_max=2024)
        >>> len(filtered)
        1
        >>> filtered[0].year
        2023
    """
    if year_min is None and year_max is None:
        return papers

    filtered = []
    for paper in papers:
        # Skip papers with missing year
        if paper.year is None:
            logger.debug(
                f"Skipping paper with missing year: {paper.title[:50]}"
            )
            continue

        # Apply year filters
        if year_min is not None and paper.year < year_min:
            logger.debug(
                f"Skipping paper before year {year_min}: "
                f"{paper.title[:50]} ({paper.year})"
            )
            continue

        if year_max is not None and paper.year > year_max:
            logger.debug(
                f"Skipping paper after year {year_max}: "
                f"{paper.title[:50]} ({paper.year})"
            )
            continue

        filtered.append(paper)

    logger.info(
        f"Year filtering complete: {len(papers)} → {len(filtered)} papers "
        f"(range: {year_min or 'any'}-{year_max or 'any'})"
    )

    return filtered


def process_paper_pipeline(
    papers: List[Paper],
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    limit: Optional[int] = None,
) -> List[Paper]:
    """
    Process papers through complete pipeline.

    Pipeline order (correct):
    1. Fetch (raw results from sources)
    2. Normalize (extract year, clean data)
    3. Deduplicate (remove duplicates by DOI/title)
    4. Filter (apply year constraints)
    5. Limit (apply max results cap)

    Args:
        papers: Raw papers from sources
        year_min: Minimum year filter
        year_max: Maximum year filter
        limit: Maximum number of papers to return

    Returns:
        List[Paper]: Processed papers

    Example:
        >>> raw_papers = fetch_from_sources(...)  # 100 papers, some duplicates
        >>> processed = process_paper_pipeline(
        ...     raw_papers,
        ...     year_min=2023,
        ...     year_max=2024,
        ...     limit=20
        ... )
        >>> len(processed) <= 20
        True
        >>> all(2023 <= p.year <= 2024 for p in processed if p.year)
        True
    """
    logger.info(
        f"Starting paper pipeline: {len(papers)} input papers, "
        f"year_range=[{year_min}, {year_max}], limit={limit}"
    )

    # Step 1: Already done (fetch)
    # Step 2: Normalize (papers already have normalized data from clients)

    # Step 3: Deduplicate
    papers = deduplicate_papers(papers)

    # Step 4: Filter by year
    papers = filter_papers_by_year(papers, year_min, year_max)

    # Step 5: Apply limit
    if limit is not None and len(papers) > limit:
        logger.info(f"Limiting papers to {limit} (from {len(papers)})")
        papers = papers[:limit]

    logger.info(f"Pipeline complete: returning {len(papers)} papers")

    return papers
