"""Chroma vector store for storing and retrieving paper embeddings."""

import logging
from typing import Dict, List, Optional

import chromadb
import numpy as np
from chromadb.config import Settings

from ..config import get_settings
from .encoder import get_encoder

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """
    Chroma vector store for paper embeddings.

    Stores paper abstracts as embeddings and enables similarity search.
    """

    def __init__(self, collection_name: str = "papers"):
        """
        Initialize Chroma vector store.

        Args:
            collection_name: Name of the Chroma collection

        Example:
            >>> store = ChromaVectorStore()
            >>> store.add_papers([paper1, paper2])
        """
        settings_config = get_settings()
        self.chroma_path = settings_config.chroma_path
        self.collection_name = collection_name
        self.encoder = get_encoder()

        # Ensure chroma directory exists
        self.chroma_path.mkdir(parents=True, exist_ok=True)

        # Initialize Chroma client
        logger.info(f"Initializing Chroma at {self.chroma_path}")
        self.client = chromadb.PersistentClient(
            path=str(self.chroma_path),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Research paper embeddings"},
        )
        logger.info(
            f"Collection '{self.collection_name}' initialized "
            f"with {self.collection.count()} embeddings"
        )

    def add_papers(
        self,
        paper_ids: List[str],
        abstracts: List[str],
        metadatas: Optional[List[Dict]] = None,
    ) -> None:
        """
        Add papers to the vector store.

        Args:
            paper_ids: List of paper IDs
            abstracts: List of paper abstracts
            metadatas: Optional list of metadata dicts

        Example:
            >>> store = ChromaVectorStore()
            >>> store.add_papers(
            ...     paper_ids=["arxiv:123", "arxiv:456"],
            ...     abstracts=["Abstract 1...", "Abstract 2..."],
            ...     metadatas=[{"title": "Paper 1"}, {"title": "Paper 2"}]
            ... )
        """
        if not paper_ids:
            logger.warning("No papers to add")
            return

        logger.info(f"Adding {len(paper_ids)} papers to vector store")

        # Generate embeddings
        embeddings = self.encoder.encode_batch(
            abstracts,
            batch_size=32,
            show_progress_bar=True,
        )

        # Convert numpy array to list for Chroma
        embeddings_list = embeddings.tolist()

        # Add to collection
        self.collection.add(
            ids=paper_ids,
            embeddings=embeddings_list,
            documents=abstracts,
            metadatas=metadatas,
        )

        logger.info(
            f"Successfully added {len(paper_ids)} papers. "
            f"Total papers in store: {self.collection.count()}"
        )

        # P2-14 fix: Prune if exceeding limit
        settings_config = get_settings()
        self.prune_if_needed(max_embeddings=settings_config.max_embeddings)

    def get_embedding(self, paper_id: str) -> Optional[np.ndarray]:
        """
        Get embedding for a specific paper.

        Args:
            paper_id: Paper ID

        Returns:
            Optional[np.ndarray]: Embedding vector or None if not found

        Example:
            >>> store = ChromaVectorStore()
            >>> emb = store.get_embedding("arxiv:123")
        """
        result = self.collection.get(
            ids=[paper_id],
            include=["embeddings"],
        )

        if result["embeddings"] is not None and len(result["embeddings"]) > 0:
            return np.array(result["embeddings"][0])

        return None

    def get_embeddings(self, paper_ids: List[str]) -> Dict[str, np.ndarray]:
        """
        Get embeddings for multiple papers.

        Args:
            paper_ids: List of paper IDs

        Returns:
            Dict[str, np.ndarray]: Map of paper_id -> embedding

        Example:
            >>> store = ChromaVectorStore()
            >>> embs = store.get_embeddings(["arxiv:123", "arxiv:456"])
        """
        result = self.collection.get(
            ids=paper_ids,
            include=["embeddings"],
        )

        embeddings = {}
        for paper_id, embedding in zip(result["ids"], result["embeddings"], strict=False):
            if embedding:
                embeddings[paper_id] = np.array(embedding)

        return embeddings

    def search_similar(
        self,
        query_text: str,
        n_results: int = 10,
    ) -> Dict:
        """
        Search for papers similar to query text.

        Args:
            query_text: Query text
            n_results: Number of results to return

        Returns:
            Dict: Chroma query results with ids, distances, metadatas, documents

        Example:
            >>> store = ChromaVectorStore()
            >>> results = store.search_similar("machine learning", n_results=5)
            >>> print(results["ids"])
        """
        # Encode query
        query_embedding = self.encoder.encode(query_text)

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            include=["distances", "metadatas", "documents"],
        )

        return results

    def delete_papers(self, paper_ids: List[str]) -> None:
        """
        Delete papers from vector store.

        Args:
            paper_ids: List of paper IDs to delete

        Example:
            >>> store = ChromaVectorStore()
            >>> store.delete_papers(["arxiv:123"])
        """
        if not paper_ids:
            return

        logger.info(f"Deleting {len(paper_ids)} papers from vector store")
        self.collection.delete(ids=paper_ids)
        logger.info(f"Deleted {len(paper_ids)} papers")

    def clear(self) -> None:
        """
        Clear all papers from the vector store.

        Warning: This will delete all stored embeddings!

        Example:
            >>> store = ChromaVectorStore()
            >>> store.clear()
        """
        logger.warning("Clearing all papers from vector store")
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Research paper embeddings"},
        )
        logger.info("Vector store cleared")

    def count(self) -> int:
        """
        Get number of papers in vector store.

        Returns:
            int: Number of papers

        Example:
            >>> store = ChromaVectorStore()
            >>> print(f"Papers in store: {store.count()}")
        """
        return self.collection.count()

    def prune_if_needed(self, max_embeddings: Optional[int] = None) -> None:
        """
        Prune oldest embeddings if count exceeds limit.

        P2-14 fix: Prevent unbounded growth of vector store.

        Args:
            max_embeddings: Maximum number of embeddings to keep (uses config default if None)

        Example:
            >>> store = ChromaVectorStore()
            >>> store.prune_if_needed()  # Uses configured max_embeddings
        """
        if max_embeddings is None:
            settings_config = get_settings()
            max_embeddings = settings_config.max_embeddings
        current_count = self.count()
        if current_count <= max_embeddings:
            return

        # Get all paper IDs
        all_docs = self.collection.get(limit=current_count)
        paper_ids = all_docs.get("ids", [])

        # Calculate how many to remove (keep max_embeddings, remove oldest)
        # Since we don't have timestamps, remove from front (oldest added first)
        num_to_remove = current_count - max_embeddings

        if num_to_remove > 0 and paper_ids:
            ids_to_remove = paper_ids[:num_to_remove]
            logger.info(
                f"Pruning {len(ids_to_remove)} old embeddings "
                f"(current: {current_count}, max: {max_embeddings})"
            )
            self.collection.delete(ids=ids_to_remove)
            logger.info(f"Pruned {len(ids_to_remove)} embeddings")

    def get_metadata(self, paper_id: str) -> Optional[Dict]:
        """
        Get metadata for a specific paper.

        Args:
            paper_id: Paper ID

        Returns:
            Optional[Dict]: Metadata dict or None if not found

        Example:
            >>> store = ChromaVectorStore()
            >>> metadata = store.get_metadata("arxiv:123")
        """
        result = self.collection.get(
            ids=[paper_id],
            include=["metadatas"],
        )

        if result["metadatas"] is not None and len(result["metadatas"]) > 0:
            return result["metadatas"][0]

        return None

    def exists(self, paper_id: str) -> bool:
        """
        Check if a paper exists in the vector store.

        Args:
            paper_id: Paper ID

        Returns:
            bool: True if paper exists, False otherwise

        Example:
            >>> store = ChromaVectorStore()
            >>> if store.exists("arxiv:123"):
            ...     print("Paper found")
        """
        result = self.collection.get(ids=[paper_id])
        return len(result["ids"]) > 0


def get_vector_store() -> ChromaVectorStore:
    """
    Get vector store instance.

    Returns:
        ChromaVectorStore: Vector store instance

    Example:
        >>> store = get_vector_store()
        >>> store.add_papers([...])
    """
    return ChromaVectorStore()
