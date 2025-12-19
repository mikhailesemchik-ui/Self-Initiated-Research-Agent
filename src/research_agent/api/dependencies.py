"""Shared dependencies for FastAPI routes."""

import logging
from typing import Annotated

from fastapi import Depends

from ..embeddings import get_encoder, get_vector_store
from ..embeddings.encoder import EmbeddingsEncoder
from ..embeddings.store import ChromaVectorStore
from ..external import get_arxiv_client, get_s2_client
from ..external.arxiv_client import ArxivClient
from ..external.s2_client import S2Client
from ..features.clustering.clusterer import PaperClusterer, get_clusterer
from ..features.ranking.scorer import PaperScorer, get_scorer

logger = logging.getLogger(__name__)


# Encoder dependency
def get_encoder_dependency() -> EmbeddingsEncoder:
    """
    Get embeddings encoder.

    Returns:
        EmbeddingsEncoder: Encoder instance
    """
    return get_encoder()


# Vector store dependency
def get_vector_store_dependency() -> ChromaVectorStore:
    """
    Get vector store.

    Returns:
        ChromaVectorStore: Vector store instance
    """
    return get_vector_store()


# arXiv client dependency
def get_arxiv_client_dependency() -> ArxivClient:
    """
    Get arXiv client.

    Returns:
        ArxivClient: arXiv client instance
    """
    return get_arxiv_client()


# S2 client dependency
def get_s2_client_dependency() -> S2Client:
    """
    Get Semantic Scholar client.

    Returns:
        S2Client: S2 client instance
    """
    return get_s2_client()


# Scorer dependency
def get_scorer_dependency() -> PaperScorer:
    """
    Get paper scorer.

    Returns:
        PaperScorer: Scorer instance
    """
    return get_scorer()


# Clusterer dependency
def get_clusterer_dependency() -> PaperClusterer:
    """
    Get paper clusterer.

    Returns:
        PaperClusterer: Clusterer instance
    """
    return get_clusterer()


# Type annotations for dependencies
EncoderDep = Annotated[EmbeddingsEncoder, Depends(get_encoder_dependency)]
VectorStoreDep = Annotated[ChromaVectorStore, Depends(get_vector_store_dependency)]
ArxivClientDep = Annotated[ArxivClient, Depends(get_arxiv_client_dependency)]
S2ClientDep = Annotated[S2Client, Depends(get_s2_client_dependency)]
ScorerDep = Annotated[PaperScorer, Depends(get_scorer_dependency)]
ClustererDep = Annotated[PaperClusterer, Depends(get_clusterer_dependency)]
