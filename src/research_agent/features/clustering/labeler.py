"""Auto-generate cluster labels from paper titles and abstracts."""

import logging
import re
from collections import Counter
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


# Common words to filter out
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "will",
    "with",
    "we",
    "this",
    "these",
    "those",
    "using",
    "used",
    "use",
    "paper",
    "study",
    "research",
    "approach",
    "method",
    "propose",
    "proposed",
    "present",
    "show",
    "results",
    "based",
    "new",
}


def extract_keywords(text: str, max_keywords: int = 20) -> List[str]:
    """
    Extract keywords from text.

    Args:
        text: Text to extract keywords from
        max_keywords: Maximum number of keywords to return

    Returns:
        List[str]: Top keywords by frequency

    Example:
        >>> text = "Machine learning deep learning neural networks"
        >>> keywords = extract_keywords(text, max_keywords=3)
        >>> print(keywords)  # ['learning', 'machine', 'deep']
    """
    # Convert to lowercase and split into words
    words = re.findall(r"\b[a-z]{3,}\b", text.lower())

    # Filter out stop words
    filtered_words = [w for w in words if w not in STOP_WORDS]

    # Count frequencies
    word_counts = Counter(filtered_words)

    # Get top keywords
    top_keywords = [word for word, _ in word_counts.most_common(max_keywords)]

    return top_keywords


def generate_cluster_label(
    papers: List[Dict[str, Any]],
    max_label_words: int = 3,
) -> str:
    """
    Generate label for a cluster from paper metadata.

    Extracts top keywords from titles and abstracts, returns
    the most common ones as a label.

    Args:
        papers: List of paper metadata dicts with 'title' and 'abstract'
        max_label_words: Maximum number of words in label (default: 3)

    Returns:
        str: Cluster label (e.g., "Machine Learning Methods")

    Example:
        >>> papers = [
        ...     {"title": "Deep Learning Study", "abstract": "Neural networks..."},
        ...     {"title": "Neural Network Methods", "abstract": "Deep learning..."},
        ... ]
        >>> label = generate_cluster_label(papers)
        >>> print(label)  # "Deep Learning Networks"
    """
    if not papers:
        return "Uncategorized"

    # Combine all titles (weighted 2x) and abstracts
    combined_text = ""
    for paper in papers:
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")

        # Weight titles more heavily
        combined_text += f"{title} {title} {abstract} "

    # Extract top keywords
    keywords = extract_keywords(combined_text, max_keywords=50)

    if not keywords:
        return "Uncategorized"

    # Take top N keywords for label
    label_words = keywords[:max_label_words]

    # Capitalize first letter of each word
    label = " ".join(word.capitalize() for word in label_words)

    logger.debug(f"Generated label '{label}' from {len(papers)} papers")

    return label
