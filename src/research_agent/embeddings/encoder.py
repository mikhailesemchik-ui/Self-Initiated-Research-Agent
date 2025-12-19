"""SentenceTransformer encoder for generating embeddings."""

import logging
from functools import lru_cache
from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingsEncoder:
    """
    Wrapper for SentenceTransformer encoder.

    Handles loading the model and encoding text to embeddings.
    Uses caching to avoid reloading the model.
    """

    def __init__(self, model_name: str | None = None):
        """
        Initialize embeddings encoder.

        Args:
            model_name: SentenceTransformer model name
                       (default: from config, bge-small-en)

        Example:
            >>> encoder = EmbeddingsEncoder()
            >>> embedding = encoder.encode("This is a test sentence")
        """
        settings = get_settings()
        self.model_name = model_name or settings.embeddings_model
        self._model: SentenceTransformer | None = None
        logger.info(f"Initializing encoder with model: {self.model_name}")

    @property
    def model(self) -> SentenceTransformer:
        """
        Get or load the SentenceTransformer model.

        Lazy loads the model on first access and caches it.

        Returns:
            SentenceTransformer: The loaded model
        """
        if self._model is None:
            logger.info(f"Loading SentenceTransformer model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info(
                f"Model loaded successfully. "
                f"Embedding dimension: {self._model.get_sentence_embedding_dimension()}"
            )
        return self._model

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode text(s) to embeddings.

        Args:
            texts: Single text string or list of texts
            batch_size: Batch size for encoding
            show_progress_bar: Show progress bar for batch encoding
            normalize: Normalize embeddings to unit length (for cosine similarity)

        Returns:
            np.ndarray: Embeddings array
                       Shape: (embedding_dim,) for single text
                       Shape: (n_texts, embedding_dim) for multiple texts

        Example:
            >>> encoder = EmbeddingsEncoder()
            >>> # Single text
            >>> emb = encoder.encode("Hello world")
            >>> print(emb.shape)  # (384,) for bge-small-en
            >>> # Multiple texts
            >>> embs = encoder.encode(["Hello", "World"])
            >>> print(embs.shape)  # (2, 384)
        """
        # Ensure texts is a list
        is_single = isinstance(texts, str)
        if is_single:
            texts = [texts]

        # Encode texts
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )

        # Return single embedding if input was single text
        if is_single:
            return embeddings[0]

        return embeddings

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this encoder.

        Returns:
            int: Embedding dimension

        Example:
            >>> encoder = EmbeddingsEncoder()
            >>> dim = encoder.get_embedding_dimension()
            >>> print(dim)  # 384 for bge-small-en
        """
        return self.model.get_sentence_embedding_dimension()

    def encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """
        Encode a large batch of texts with progress bar.

        Convenience method for encoding many texts at once.

        Args:
            texts: List of texts to encode
            batch_size: Batch size for processing
            show_progress_bar: Show progress bar

        Returns:
            np.ndarray: Embeddings array of shape (n_texts, embedding_dim)

        Example:
            >>> encoder = EmbeddingsEncoder()
            >>> texts = ["Paper 1 abstract...", "Paper 2 abstract...", ...]
            >>> embeddings = encoder.encode_batch(texts, batch_size=64)
        """
        logger.info(f"Encoding {len(texts)} texts in batches of {batch_size}")
        embeddings = self.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
        logger.info(f"Encoded {len(texts)} texts successfully")
        return embeddings


@lru_cache
def get_encoder() -> EmbeddingsEncoder:
    """
    Get cached embeddings encoder instance.

    Returns:
        EmbeddingsEncoder: Singleton encoder instance

    Example:
        >>> encoder = get_encoder()
        >>> embedding = encoder.encode("Some text")
    """
    return EmbeddingsEncoder()
