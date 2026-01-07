"""Paper clustering with auto-k selection using silhouette score."""

import logging
from typing import List, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from ...embeddings import get_vector_store
from ...models.cluster import TopicCluster
from .labeler import (
    ensure_label_distinctiveness,
    generate_cluster_label,
    generate_cluster_label_tfidf,
)

logger = logging.getLogger(__name__)


def auto_select_k(
    embeddings: np.ndarray,
    min_k: int = 2,
    max_k: int = 10,
) -> int:
    """
    Automatically select optimal number of clusters using silhouette score.

    P1-7 fix: Enforce min_k=2 to prevent single-cluster results.

    Args:
        embeddings: Paper embeddings matrix (n_papers, embedding_dim)
        min_k: Minimum number of clusters (default: 2)
        max_k: Maximum number of clusters (default: 10)

    Returns:
        int: Optimal number of clusters (always >= 2)

    Raises:
        ValueError: If embeddings has fewer than min_k samples

    Example:
        >>> embeddings = np.random.rand(10, 384)
        >>> k = auto_select_k(embeddings, min_k=2, max_k=5)
        >>> print(k)  # Optimal k between 2 and 5
    """
    n_samples = len(embeddings)

    # P1-7 fix: Force min_k to be at least 2
    min_k = max(min_k, 2)

    if n_samples < min_k:
        raise ValueError(
            f"Need at least {min_k} samples for clustering, got {n_samples}"
        )

    # Limit max_k to sqrt(n_samples) as heuristic, but be less aggressive
    # Use 2*sqrt(n) to allow more clusters for larger datasets
    max_k_limit = min(max_k, max(min_k + 1, int(2 * np.sqrt(n_samples))))

    # Also ensure max_k < n_samples
    max_k_limit = min(max_k_limit, n_samples - 1)

    # Enforce that max_k_limit >= min_k
    if max_k_limit < min_k:
        logger.warning(
            f"max_k_limit ({max_k_limit}) < min_k ({min_k}), "
            f"using min_k={min_k}"
        )
        max_k_limit = min_k

    best_k = min_k
    best_score = -1.0

    logger.info(f"Searching for optimal k in range [{min_k}, {max_k_limit}]")

    # P1-8 fix: Use fixed random seed for reproducibility
    for k in range(min_k, max_k_limit + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

        # Silhouette score requires at least 2 clusters and 2 samples
        if len(set(labels)) < 2:
            logger.warning(f"k={k} produced fewer than 2 clusters, skipping")
            continue

        try:
            score = silhouette_score(embeddings, labels)
            logger.debug(f"k={k}, silhouette_score={score:.4f}")

            if score > best_score:
                best_score = score
                best_k = k
        except Exception as e:
            logger.warning(f"Failed to compute silhouette for k={k}: {e}")
            continue

    # Fallback: if all silhouette scores failed or were negative, use min_k
    if best_score < 0:
        logger.warning(
            f"All silhouette scores were negative or failed, "
            f"falling back to min_k={min_k}"
        )
        best_k = min_k

    logger.info(f"Selected k={best_k} with silhouette_score={best_score:.4f}")

    # Final sanity check: ensure result is at least min_k
    return max(best_k, min_k)


class PaperClusterer:
    """
    Cluster papers using k-means on embeddings.

    Uses auto-k selection with silhouette score to find optimal
    number of clusters.
    """

    def __init__(self):
        """
        Initialize paper clusterer.

        Example:
            >>> clusterer = PaperClusterer()
            >>> clusters = clusterer.cluster_papers(paper_ids, query="ML")
        """
        self.vector_store = get_vector_store()

    def cluster_papers(
        self,
        paper_ids: List[str],
        query: str,
        n_clusters: Optional[int] = None,
        min_k: int = 2,
        max_k: int = 10,
    ) -> List[TopicCluster]:
        """
        Cluster papers using k-means on embeddings.

        Args:
            paper_ids: List of paper IDs to cluster
            query: Query string (for cluster metadata)
            n_clusters: Number of clusters (auto-detect if None)
            min_k: Minimum k for auto-selection (default: 2)
            max_k: Maximum k for auto-selection (default: 10)

        Returns:
            List[TopicCluster]: Clusters with auto-generated labels

        Raises:
            ValueError: If fewer than min_k papers provided
            ValueError: If embeddings not found for papers

        Example:
            >>> clusterer = PaperClusterer()
            >>> clusters = clusterer.cluster_papers(
            ...     ["arxiv:2401.1", "arxiv:2401.2", "arxiv:2401.3"],
            ...     query="machine learning"
            ... )
            >>> print(len(clusters))  # Number of auto-detected clusters
        """
        if len(paper_ids) < min_k:
            raise ValueError(
                f"Need at least {min_k} papers for clustering, got {len(paper_ids)}"
            )

        logger.info(f"Clustering {len(paper_ids)} papers")

        # P1-1 fix: Sort paper_ids for deterministic ordering
        # This ensures same input always produces same output
        sorted_paper_ids = sorted(paper_ids)

        # Get embeddings for all papers (in sorted order)
        embeddings_list = []
        valid_paper_ids = []

        for paper_id in sorted_paper_ids:
            embedding = self.vector_store.get_embedding(paper_id)
            if embedding is not None:
                embeddings_list.append(embedding)
                valid_paper_ids.append(paper_id)
            else:
                logger.warning(f"No embedding found for {paper_id}, skipping")

        if len(embeddings_list) < min_k:
            raise ValueError(
                f"Need at least {min_k} papers with embeddings, "
                f"got {len(embeddings_list)}"
            )

        embeddings = np.array(embeddings_list)

        # Auto-select k if not provided
        if n_clusters is None:
            k = auto_select_k(embeddings, min_k=min_k, max_k=max_k)
        else:
            k = n_clusters
            logger.info(f"Using provided k={k}")

        # Run k-means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

        logger.info(f"Clustered into {k} groups")

        # Group papers by cluster
        clusters_dict = {}
        for paper_id, label in zip(valid_paper_ids, labels):
            label_int = int(label)
            if label_int not in clusters_dict:
                clusters_dict[label_int] = []
            clusters_dict[label_int].append(paper_id)

        # Collect ALL paper metadata for TF-IDF IDF calculation
        all_papers_metadata = []
        for paper_id in valid_paper_ids:
            metadata = self.vector_store.get_metadata(paper_id)
            if metadata:
                all_papers_metadata.append(metadata)

        # Create TopicCluster objects with TF-IDF labels
        clusters = []
        for _cluster_id, cluster_paper_ids in clusters_dict.items():
            # Get papers for label generation
            papers_in_cluster = []
            for paper_id in cluster_paper_ids:
                metadata = self.vector_store.get_metadata(paper_id)
                if metadata:
                    papers_in_cluster.append(metadata)

            # Generate label using TF-IDF (falls back to frequency if needed)
            if len(all_papers_metadata) >= 2:
                label = generate_cluster_label_tfidf(
                    papers_in_cluster, all_papers_metadata
                )
            else:
                label = generate_cluster_label(papers_in_cluster)

            cluster = TopicCluster(
                label=label,
                paper_ids=cluster_paper_ids,
                query=query,
            )
            clusters.append(cluster)

        # Ensure no duplicate labels
        clusters = ensure_label_distinctiveness(clusters)

        # P1-1 fix: Sort clusters by label for deterministic output ordering
        clusters.sort(key=lambda c: c.label)

        logger.info(
            f"Created {len(clusters)} clusters: "
            f"{[c.label for c in clusters]}"
        )

        return clusters


def get_clusterer() -> PaperClusterer:
    """
    Get paper clusterer instance.

    Returns:
        PaperClusterer: Clusterer instance

    Example:
        >>> clusterer = get_clusterer()
        >>> clusters = clusterer.cluster_papers(paper_ids, "query")
    """
    return PaperClusterer()
