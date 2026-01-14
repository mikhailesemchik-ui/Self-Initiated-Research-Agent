"""Generate clarifying questions based on search results."""

import logging
from typing import Any, Dict, List

from ...models.cluster import TopicCluster
from ...models.paper import ScoredPaper

logger = logging.getLogger(__name__)


def generate_clarifying_questions(
    papers: List[ScoredPaper],
    clusters: List[TopicCluster],
    query: str,
) -> List[Dict[str, Any]]:
    """
    Generate 3-5 clarifying questions based on search results.

    Questions help refine the search by asking about:
    - Year range preferences
    - Topic focus (from clusters)
    - Methodology preferences
    - Citation threshold
    - Source preferences

    Args:
        papers: List of scored papers
        clusters: List of topic clusters
        query: Original search query

    Returns:
        List[Dict]: List of questions with 'question' and 'options' keys

    Example:
        >>> papers = [paper1, paper2, paper3]
        >>> clusters = [cluster1, cluster2]
        >>> questions = generate_clarifying_questions(papers, clusters, "ML")
        >>> print(questions[0]['question'])
        'Results span 2020-2024. Focus on specific period?'
    """
    if not papers:
        return []

    logger.info(f"Generating clarifying questions for {len(papers)} papers")

    questions = []

    # Question 1: Year range
    years = [p.year for p in papers if p.year is not None]
    if years:
        min_year = min(years)
        max_year = max(years)

        if max_year - min_year > 2:  # Only ask if there's a meaningful range
            questions.append(
                {
                    "question": f"Results span {min_year}-{max_year}. Focus on specific period?",
                    "options": [
                        f"Recent only ({max_year - 2}-{max_year})",
                        f"Last 5 years ({max_year - 5}-{max_year})",
                        "All years",
                    ],
                    "key": "year_range",
                }
            )

    # Question 2: Topic focus (from clusters)
    if len(clusters) >= 2:
        cluster_labels = [c.label for c in clusters[:5]]  # Top 5 clusters
        questions.append(
            {
                "question": f"Found {len(clusters)} topics. Which interests you most?",
                "options": cluster_labels + ["All topics equally"],
                "key": "topic_focus",
            }
        )

    # Question 3: Citation threshold
    citations = [p.citations or 0 for p in papers]
    avg_citations = sum(citations) / len(citations) if citations else 0
    uncited_count = sum(1 for c in citations if c == 0)

    if uncited_count > len(papers) * 0.2:  # If >20% are uncited
        questions.append(
            {
                "question": f"{uncited_count} papers have no citations yet. Include them?",
                "options": [
                    "Include all papers",
                    f"Only cited papers (avg: {avg_citations:.0f} citations)",
                    "Only highly-cited (100+ citations)",
                ],
                "key": "citation_threshold",
            }
        )

    # Question 4: Methodology preference
    # Check if papers mention different methodologies
    all_text = " ".join(f"{p.title} {p.abstract}" for p in papers).lower()

    method_types = []
    if "empirical" in all_text or "experiment" in all_text:
        method_types.append("Empirical/Experimental")
    if "theoretical" in all_text or "theory" in all_text:
        method_types.append("Theoretical")
    if "survey" in all_text or "review" in all_text:
        method_types.append("Survey/Review")

    if len(method_types) >= 2:
        questions.append(
            {
                "question": "What type of papers are you most interested in?",
                "options": method_types + ["All types"],
                "key": "methodology_type",
            }
        )

    # Question 5: Source preference
    sources = [p.source for p in papers]
    arxiv_count = sum(1 for s in sources if s == "arxiv")
    s2_count = sum(1 for s in sources if s == "s2")

    if arxiv_count > 0 and s2_count > 0:
        questions.append(
            {
                "question": f"Found {arxiv_count} arXiv and {s2_count} S2 papers. Preference?",
                "options": [
                    "arXiv preprints (faster, cutting-edge)",
                    "Semantic Scholar (peer-reviewed focus)",
                    "Both sources",
                ],
                "key": "source_preference",
            }
        )

    # Limit to 5 questions
    questions = questions[:5]

    logger.info(f"Generated {len(questions)} clarifying questions")

    return questions


def get_clarifier():
    """
    Get clarifier function.

    Returns:
        Callable: Clarifier function

    Example:
        >>> clarifier = get_clarifier()
        >>> questions = clarifier(papers, clusters, "query")
    """
    return generate_clarifying_questions
