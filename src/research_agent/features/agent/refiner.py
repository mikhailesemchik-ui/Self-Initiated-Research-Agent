"""Refine query and filters based on user answers."""

import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def refine_query(
    original_query: str,
    answers: Dict[str, str],
) -> Dict[str, any]:
    """
    Refine search query and filters based on user answers.

    Args:
        original_query: Original search query
        answers: Dict mapping question keys to user answers

    Returns:
        Dict: Refined search parameters with keys:
            - query: Refined query string
            - year_min: Minimum year filter (optional)
            - year_max: Maximum year filter (optional)
            - min_citations: Minimum citations filter (optional)
            - sources: List of sources to search (optional)
            - topic_filter: Topic to focus on (optional)

    Example:
        >>> answers = {
        ...     "year_range": "Recent only (2022-2024)",
        ...     "citation_threshold": "Only highly-cited (100+ citations)"
        ... }
        >>> refined = refine_query("machine learning", answers)
        >>> print(refined['year_min'])  # 2022
    """
    logger.info(f"Refining query '{original_query}' with {len(answers)} answers")

    refined = {
        "query": original_query,
    }

    # Process year range answer
    if "year_range" in answers:
        year_answer = answers["year_range"]

        # Extract years from answer like "Recent only (2022-2024)"
        year_match = re.search(r"\((\d{4})-(\d{4})\)", year_answer)
        if year_match:
            refined["year_min"] = int(year_match.group(1))
            refined["year_max"] = int(year_match.group(2))
            logger.debug(
                f"Refined year range: {refined['year_min']}-{refined['year_max']}"
            )

    # Process topic focus answer
    if "topic_focus" in answers:
        topic = answers["topic_focus"]
        if topic != "All topics equally" and topic != "All topics":
            # Add topic keywords to query
            refined["query"] = f"{original_query} {topic}"
            refined["topic_filter"] = topic
            logger.debug(f"Refined query with topic: {refined['query']}")

    # Process citation threshold answer
    if "citation_threshold" in answers:
        citation_answer = answers["citation_threshold"]

        if "highly-cited" in citation_answer.lower():
            # Extract threshold like "100+" from answer
            threshold_match = re.search(r"(\d+)\+", citation_answer)
            if threshold_match:
                refined["min_citations"] = int(threshold_match.group(1))
            else:
                refined["min_citations"] = 100  # Default
            logger.debug(f"Refined min citations: {refined['min_citations']}")

        elif "only cited" in citation_answer.lower():
            refined["min_citations"] = 1  # Exclude uncited
            logger.debug("Refined to exclude uncited papers")

    # Process methodology type answer
    if "methodology_type" in answers:
        method_type = answers["methodology_type"]
        if method_type != "All types":
            # Add methodology keywords to query
            if "empirical" in method_type.lower():
                refined["query"] = f"{refined['query']} empirical experimental"
            elif "theoretical" in method_type.lower():
                refined["query"] = f"{refined['query']} theoretical theory"
            elif "survey" in method_type.lower() or "review" in method_type.lower():
                refined["query"] = f"{refined['query']} survey review"
            logger.debug(f"Refined query with methodology: {refined['query']}")

    # Process source preference answer
    if "source_preference" in answers:
        source_answer = answers["source_preference"]

        if "arxiv" in source_answer.lower() and "both" not in source_answer.lower():
            refined["sources"] = ["arxiv"]
            logger.debug("Refined to arXiv only")
        elif "semantic scholar" in source_answer.lower() or "s2" in source_answer.lower():
            if "both" not in source_answer.lower():
                refined["sources"] = ["s2"]
                logger.debug("Refined to S2 only")

    logger.info(
        f"Refined query: '{refined['query']}' with {len(refined) - 1} filters"
    )

    return refined


def get_refiner():
    """
    Get refiner function.

    Returns:
        Callable: Refiner function

    Example:
        >>> refiner = get_refiner()
        >>> refined = refiner("query", {"year_range": "Recent only (2022-2024)"})
    """
    return refine_query
