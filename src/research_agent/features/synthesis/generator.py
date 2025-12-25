"""Generate markdown synthesis from papers without hallucination."""

import logging
from collections import Counter
from typing import List

from ...models.cluster import TopicCluster
from ...models.paper import ScoredPaper

logger = logging.getLogger(__name__)

# Common methodology keywords
METHODOLOGY_KEYWORDS = {
    "transformer": "Transformer-based",
    "neural network": "Neural Network",
    "deep learning": "Deep Learning",
    "machine learning": "Machine Learning",
    "reinforcement learning": "Reinforcement Learning",
    "supervised learning": "Supervised Learning",
    "unsupervised learning": "Unsupervised Learning",
    "retrieval": "Retrieval-based",
    "generation": "Generative",
    "classification": "Classification",
    "regression": "Regression",
    "clustering": "Clustering",
    "embedding": "Embedding-based",
    "attention": "Attention Mechanism",
    "cnn": "Convolutional Neural Network",
    "rnn": "Recurrent Neural Network",
    "lstm": "LSTM",
    "gpt": "GPT-based",
    "bert": "BERT-based",
    "llm": "Large Language Model",
}


def format_citation(paper: ScoredPaper) -> str:
    """
    Format paper as inline citation link.

    Args:
        paper: Paper to cite

    Returns:
        str: Markdown citation like [arxiv:2401.1](url)

    Example:
        >>> paper = ScoredPaper(paper_id="arxiv:2401.1", url="https://...", ...)
        >>> cite = format_citation(paper)
        >>> print(cite)  # [arxiv:2401.1](https://...)
    """
    if paper.url:
        return f"[{paper.paper_id}]({paper.url})"
    else:
        return f"[{paper.paper_id}]"


def extract_first_sentence(text: str, max_length: int = 200) -> str:
    """
    Extract first sentence or truncate to max length.

    Args:
        text: Text to extract from
        max_length: Maximum length (default: 200)

    Returns:
        str: First sentence or truncated text

    Example:
        >>> text = "This is first. This is second."
        >>> extract_first_sentence(text)
        'This is first.'
    """
    # Find first sentence ending
    min_idx = len(text)
    found_delimiter = False

    for delimiter in [".", "!", "?"]:
        idx = text.find(delimiter)
        if idx != -1 and idx < min_idx and idx < max_length:
            min_idx = idx
            found_delimiter = True

    if found_delimiter:
        return text[: min_idx + 1].strip()

    # No sentence ending found, truncate
    if len(text) > max_length:
        return text[:max_length].strip() + "..."

    return text.strip()


def extract_themes(papers: List[ScoredPaper], top_n: int = 5) -> List[str]:
    """
    Extract top themes from paper titles and abstracts.

    Args:
        papers: List of papers
        top_n: Number of top themes to return

    Returns:
        List[str]: Top themes by frequency

    Example:
        >>> papers = [paper1, paper2, paper3]
        >>> themes = extract_themes(papers, top_n=3)
        >>> print(themes)  # ['machine learning', 'deep learning', 'neural networks']
    """
    # Combine titles and abstracts
    combined_text = ""
    for paper in papers:
        combined_text += f"{paper.title} {paper.abstract} "

    # Extract keywords (reuse logic from clustering labeler)
    from ..clustering.labeler import extract_keywords

    keywords = extract_keywords(combined_text, max_keywords=50)

    # Group into 2-3 word phrases by taking adjacent pairs
    themes = []
    for i in range(len(keywords) - 1):
        phrase = f"{keywords[i]} {keywords[i+1]}"
        themes.append(phrase)

    # Also include single keywords
    themes.extend(keywords[:top_n])

    # Count frequencies
    theme_counts = Counter(themes)

    # Get top N
    top_themes = [theme for theme, _ in theme_counts.most_common(top_n)]

    return top_themes


def analyze_methodologies(papers: List[ScoredPaper]) -> List[str]:
    """
    Analyze methodologies mentioned in papers.

    Args:
        papers: List of papers

    Returns:
        List[str]: Methodologies found in papers

    Example:
        >>> papers = [paper_with_transformer, paper_with_bert]
        >>> methods = analyze_methodologies(papers)
        >>> print(methods)  # ['Transformer-based', 'BERT-based']
    """
    found_methods = set()

    for paper in papers:
        text = f"{paper.title} {paper.abstract}".lower()

        for keyword, method_name in METHODOLOGY_KEYWORDS.items():
            if keyword in text:
                found_methods.add(method_name)

    return sorted(found_methods)


def generate_synthesis(
    papers: List[ScoredPaper],
    clusters: List[TopicCluster],
    query: str,
) -> str:
    """
    Generate markdown synthesis from papers.

    CRITICAL: Uses ONLY fetched paper data - NO hallucinations.

    Args:
        papers: List of scored papers
        clusters: List of topic clusters
        query: Original query

    Returns:
        str: Markdown synthesis report

    Example:
        >>> papers = [paper1, paper2, paper3]
        >>> clusters = [cluster1, cluster2]
        >>> synthesis = generate_synthesis(papers, clusters, "machine learning")
        >>> print(synthesis)  # Markdown report with citations
    """
    if not papers:
        return "No papers found for synthesis."

    logger.info(f"Generating synthesis for {len(papers)} papers")

    # Extract themes
    themes = extract_themes(papers, top_n=5)

    # Analyze methodologies
    methodologies = analyze_methodologies(papers)

    # Citation statistics
    total_citations = sum(p.citations or 0 for p in papers)
    avg_citations = total_citations / len(papers) if papers else 0
    most_cited = max(papers, key=lambda p: p.citations or 0)

    # Year range
    years = [p.year for p in papers if p.year is not None]
    year_range = f"{min(years)}-{max(years)}" if years else "N/A"

    # Build markdown report
    md_lines = []

    # Header
    md_lines.append(f"# Research Synthesis: {query}\n")
    md_lines.append(f"**Papers Analyzed:** {len(papers)}\n")
    md_lines.append(f"**Year Range:** {year_range}\n")
    md_lines.append(f"**Topic Clusters:** {len(clusters)}\n")
    md_lines.append("\n---\n")

    # Overview
    md_lines.append("## Overview\n")
    md_lines.append(
        f"This synthesis analyzes {len(papers)} papers related to '{query}'. "
        f"The papers span from {year_range} and have been organized into "
        f"{len(clusters)} thematic clusters.\n"
    )

    # Key Themes
    md_lines.append("\n## Key Themes\n")
    if themes:
        for i, theme in enumerate(themes, 1):
            md_lines.append(f"{i}. {theme.title()}\n")
    else:
        md_lines.append("No major themes identified.\n")

    # Topic Clusters
    md_lines.append("\n## Topic Clusters\n")
    for cluster in clusters:
        md_lines.append(f"\n### {cluster.label}\n")
        md_lines.append(f"**Papers in cluster:** {len(cluster.paper_ids)}\n\n")

        # List papers in this cluster
        cluster_papers = [p for p in papers if p.paper_id in cluster.paper_ids]
        for paper in cluster_papers[:5]:  # Show top 5
            citation = format_citation(paper)
            summary = extract_first_sentence(paper.abstract, max_length=150)
            md_lines.append(f"- **{paper.title}** {citation}\n")
            md_lines.append(f"  - {summary}\n")

    # Methodologies
    md_lines.append("\n## Methodologies\n")
    if methodologies:
        md_lines.append("The following methodologies were identified:\n\n")
        for method in methodologies:
            # Count papers using this method
            count = sum(
                1
                for p in papers
                if any(
                    kw in f"{p.title} {p.abstract}".lower()
                    for kw, m in METHODOLOGY_KEYWORDS.items()
                    if m == method
                )
            )
            md_lines.append(f"- **{method}** ({count} papers)\n")
    else:
        md_lines.append("No specific methodologies identified.\n")

    # Citation Analysis
    md_lines.append("\n## Citation Analysis\n")

    # Count papers without citation data and analyze sources
    papers_without_citations = sum(1 for p in papers if p.citations is None)
    arxiv_papers = sum(1 for p in papers if p.source == "arxiv")

    # Add source note if many papers lack citation data
    if papers_without_citations > 0:
        if arxiv_papers > 0 and arxiv_papers >= papers_without_citations * 0.5:
            md_lines.append(
                f"*Note: {papers_without_citations} of {len(papers)} papers lack citation data. "
                f"arXiv ({arxiv_papers} papers) does not provide citation counts. "
                f"Citation metrics below are based on papers with available data.*\n\n"
            )
        else:
            md_lines.append(
                f"*Note: {papers_without_citations} of {len(papers)} papers lack citation data. "
                f"Metrics below are based on papers with available data.*\n\n"
            )

    md_lines.append(f"- **Total Citations:** {total_citations:,}\n")
    md_lines.append(f"- **Average Citations:** {avg_citations:.1f}\n")
    md_lines.append(
        f"- **Most Cited Paper:** {most_cited.title} "
        f"{format_citation(most_cited)} ({most_cited.citations or 0} citations)\n"
    )

    # Top Papers by Score
    md_lines.append("\n## Top Papers by Relevance\n")
    top_papers = sorted(papers, key=lambda p: p.total_score, reverse=True)[:10]
    for i, paper in enumerate(top_papers, 1):
        citation = format_citation(paper)
        md_lines.append(
            f"{i}. **{paper.title}** {citation} "
            f"(score: {paper.total_score:.3f}, citations: {paper.citations or 0})\n"
        )

    synthesis = "".join(md_lines)
    logger.info(f"Generated synthesis: {len(synthesis)} characters")

    return synthesis


def get_synthesis_generator():
    """
    Get synthesis generator function.

    Returns:
        Callable: Synthesis generator function

    Example:
        >>> generator = get_synthesis_generator()
        >>> synthesis = generator(papers, clusters, "query")
    """
    return generate_synthesis
