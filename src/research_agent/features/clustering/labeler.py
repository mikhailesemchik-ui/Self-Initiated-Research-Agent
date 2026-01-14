"""Auto-generate cluster labels from paper titles and abstracts using TF-IDF."""

import logging
import re
from collections import Counter
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ...models.cluster import TopicCluster

logger = logging.getLogger(__name__)


# Basic English stopwords
BASIC_STOP_WORDS = {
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
    "been",
    "being",
    "have",
    "had",
    "having",
    "do",
    "does",
    "did",
    "but",
    "if",
    "or",
    "because",
    "until",
    "while",
    "can",
    "could",
    "would",
    "should",
    "may",
    "might",
    "must",
    "shall",
}

# Academic generic words to filter out
ACADEMIC_STOP_WORDS = {
    # Common academic terms
    "paper",
    "study",
    "research",
    "approach",
    "method",
    "methods",
    "propose",
    "proposed",
    "present",
    "presented",
    "show",
    "shows",
    "shown",
    "demonstrate",
    "demonstrates",
    "demonstrated",
    "results",
    "result",
    "based",
    "new",
    "novel",
    "using",
    "used",
    "use",
    # Generic technical terms
    "model",
    "models",
    "data",
    "dataset",
    "datasets",
    "system",
    "systems",
    "performance",
    "analysis",
    "problem",
    "problems",
    "solution",
    "solutions",
    "algorithm",
    "algorithms",
    "framework",
    "frameworks",
    "implementation",
    "evaluation",
    "experiment",
    "experiments",
    "experimental",
    "effective",
    "efficient",
    "state",
    "art",
    "work",
    "works",
    # Comparison/evaluation words
    "better",
    "best",
    "improve",
    "improved",
    "improving",
    "improvement",
    "achieve",
    "achieved",
    "achieves",
    "achieving",
    "outperform",
    "outperforms",
    # Generic actions
    "develop",
    "developed",
    "developing",
    "design",
    "designed",
    "designing",
    "introduce",
    "introduced",
    "introducing",
    "apply",
    "applied",
    "applying",
    # Quantifiers
    "different",
    "various",
    "several",
    "multiple",
    "many",
    "some",
    "other",
    "first",
    "second",
    "third",
    "one",
    "two",
    "three",
}

# XML/MathML artifacts to filter out (appear in corrupted paper data)
XML_ARTIFACT_WORDS = {
    # MathML namespace artifacts
    "mml",
    "xmlns",
    "xlink",
    "mathml",
    "href",
    # URL fragments
    "http",
    "https",
    "www",
    "org",
    "com",
    "net",
    # Common XML element names that leak into text
    "inline",
    "formula",
    "annotation",
    "semantic",
    "semantics",
    "mi",
    "mo",
    "mn",
    "ms",
    "mrow",
    "msup",
    "msub",
    "mfrac",
    "mroot",
    "mtable",
    "mtr",
    "mtd",
    "mtext",
    "mspace",
    "mover",
    "munder",
    # HTML artifacts
    "div",
    "span",
    "class",
    "style",
    "width",
    "height",
    "img",
    "src",
    "alt",
    "rel",
    # LaTeX artifacts
    "tex",
    "latex",
    "mathrm",
    "mathbf",
    "mathit",
    "textit",
    "textbf",
}

# Combined stopwords
STOP_WORDS = BASIC_STOP_WORDS | ACADEMIC_STOP_WORDS | XML_ARTIFACT_WORDS


def extract_keywords(text: str, max_keywords: int = 20) -> List[str]:
    """
    Extract keywords from text using frequency counting.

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
    Generate label for a cluster from paper metadata (frequency-based).

    This is the original frequency-based implementation.
    Use generate_cluster_label_tfidf for better quality labels.

    Args:
        papers: List of paper metadata dicts with 'title' and 'abstract'
        max_label_words: Maximum number of words in label (default: 3)

    Returns:
        str: Cluster label (e.g., "Machine Learning Methods")
    """
    if not papers:
        return "Uncategorized"

    # Combine all titles (weighted 2x) and abstracts
    combined_text = ""
    for paper in papers:
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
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


def generate_cluster_label_tfidf(
    cluster_papers: List[Dict[str, Any]],
    all_papers: List[Dict[str, Any]],
    max_label_words: int = 3,
    ngram_range: tuple = (1, 2),
) -> str:
    """
    Generate label for a cluster using TF-IDF weighting.

    TF-IDF helps identify terms that are distinctive to this cluster
    compared to other papers, producing more specific labels.

    Args:
        cluster_papers: Papers in this cluster
        all_papers: All papers (for IDF calculation)
        max_label_words: Maximum words in label (default: 3)
        ngram_range: N-gram range for TfidfVectorizer (default: 1-2 grams)

    Returns:
        str: Cluster label with distinctive terms

    Example:
        >>> cluster = [{"title": "BERT Fine-tuning", "abstract": "..."}]
        >>> all_papers = [...]  # All papers in dataset
        >>> label = generate_cluster_label_tfidf(cluster, all_papers)
        >>> print(label)  # "Bert Fine-tuning"
    """
    if not cluster_papers:
        return "Uncategorized"

    # Build cluster text (title weighted 2x)
    cluster_text = " ".join(
        f"{p.get('title', '')} {p.get('title', '')} {p.get('abstract', '')}" for p in cluster_papers
    )

    # Build corpus from all papers
    all_texts = [f"{p.get('title', '')} {p.get('abstract', '')}" for p in all_papers]

    # Add cluster text to corpus if not already there
    if cluster_text not in all_texts:
        all_texts.append(cluster_text)

    # Need at least 2 documents for IDF
    if len(all_texts) < 2:
        return generate_cluster_label(cluster_papers, max_label_words)

    try:
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            stop_words=list(STOP_WORDS),
            max_features=200,
            min_df=1,
            token_pattern=r"\b[a-zA-Z]{3,}\b",  # Words with 3+ letters
        )

        # Fit on all papers
        vectorizer.fit(all_texts)

        # Transform cluster text
        cluster_tfidf = vectorizer.transform([cluster_text])
        feature_names = vectorizer.get_feature_names_out()

        # Get top terms by TF-IDF score
        scores = cluster_tfidf.toarray()[0]
        top_indices = np.argsort(scores)[::-1]

        # Minimum TF-IDF score threshold for quality n-grams
        # Below this, terms are too weak to form coherent labels
        min_ngram_score = 0.02

        # Select top terms, filtering stopwords and avoiding word overlap
        candidates: list[str] = []
        used_words: set[str] = set()  # Track words already in label to avoid redundancy

        def _count_total_words() -> int:
            """Count actual words in candidates, not number of terms."""
            return sum(len(c.split()) for c in candidates)

        # First pass: prefer multi-word n-grams (more specific)
        for idx in top_indices:
            if scores[idx] < min_ngram_score:
                break  # Stop if TF-IDF scores too weak for coherent labels

            term = feature_names[idx]
            term_lower = term.lower()
            parts = term_lower.split()

            # Skip single words in first pass (prefer n-grams)
            if len(parts) == 1:
                continue

            # Skip if term is in stopwords or all parts are stopwords
            if all(p in STOP_WORDS for p in parts):
                continue

            # Skip if any word in this term is already used (avoid redundancy)
            term_words = set(parts)
            if term_words & used_words:
                continue

            # Check if adding this term would exceed word limit
            if _count_total_words() + len(parts) > max_label_words:
                continue

            candidates.append(term.title())
            used_words.update(term_words)

            if _count_total_words() >= max_label_words:
                break

        # Second pass: add single words only if highly distinctive
        # Use a much higher threshold (4x) to filter out generic terms like "Well"
        # but allow highly distinctive terms like "BERT" or "Quantum"
        min_single_word_score = min_ngram_score * 4  # 0.08

        if _count_total_words() < max_label_words:
            for idx in top_indices:
                # Much stricter threshold for single words
                if scores[idx] < min_single_word_score:
                    break

                term = feature_names[idx]
                term_lower = term.lower()
                parts = term_lower.split()

                # Only single words in this pass
                if len(parts) != 1:
                    continue

                # Skip very short words
                if len(term) < 4:
                    continue

                # Skip stopwords
                if term_lower in STOP_WORDS:
                    continue

                # Skip if word already used
                if term_lower in used_words:
                    continue

                candidates.append(term.title())
                used_words.add(term_lower)

                if _count_total_words() >= max_label_words:
                    break

        if not candidates:
            return generate_cluster_label(cluster_papers, max_label_words)

        label = " ".join(candidates)
        logger.debug(f"TF-IDF label '{label}' from {len(cluster_papers)} papers")

        return label

    except Exception as e:
        logger.warning(f"TF-IDF labeling failed: {e}, falling back to frequency")
        return generate_cluster_label(cluster_papers, max_label_words)


def ensure_label_distinctiveness(
    clusters: List[TopicCluster],
) -> List[TopicCluster]:
    """
    Ensure no two clusters have identical labels.

    If duplicate labels are found, adds a numeric suffix to distinguish them.

    Args:
        clusters: List of clusters to check

    Returns:
        List[TopicCluster]: Clusters with unique labels

    Example:
        >>> clusters = [TopicCluster(label="Deep Learning", ...),
        ...             TopicCluster(label="Deep Learning", ...)]
        >>> unique = ensure_label_distinctiveness(clusters)
        >>> print([c.label for c in unique])  # ["Deep Learning", "Deep Learning (2)"]
    """
    if not clusters:
        return clusters

    seen_labels: Dict[str, int] = {}
    result = []

    for cluster in clusters:
        base_label = cluster.label

        if base_label in seen_labels:
            # Collision - add distinguishing suffix
            count = seen_labels[base_label] + 1
            seen_labels[base_label] = count
            # Create new cluster with modified label
            cluster.label = f"{base_label} ({count})"
            logger.info(f"Label collision: '{base_label}' -> '{cluster.label}'")
        else:
            seen_labels[base_label] = 1

        result.append(cluster)

    return result


def calculate_label_distinctiveness(clusters: List[TopicCluster]) -> float:
    """
    Calculate label distinctiveness score.

    Returns ratio of unique labels to total labels.
    Score of 1.0 means all labels are unique.

    Args:
        clusters: List of clusters to evaluate

    Returns:
        float: Distinctiveness score (0.0 to 1.0)

    Example:
        >>> clusters = [TopicCluster(label="A"), TopicCluster(label="B")]
        >>> score = calculate_label_distinctiveness(clusters)
        >>> print(score)  # 1.0 (all unique)
    """
    if not clusters:
        return 1.0

    labels = [c.label for c in clusters]
    unique_count = len(set(labels))

    return unique_count / len(labels)
