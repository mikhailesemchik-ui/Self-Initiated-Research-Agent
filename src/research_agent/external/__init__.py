"""External API clients for fetching papers."""

from .arxiv_client import ArxivClient, get_arxiv_client
from .base_client import BaseHTTPClient, RateLimiter, SimpleCache, rate_limited
from .openalex_client import OpenAlexClient, get_openalex_client
from .s2_client import SemanticScholarClient, get_s2_client

__all__ = [
    "BaseHTTPClient",
    "RateLimiter",
    "SimpleCache",
    "rate_limited",
    "ArxivClient",
    "OpenAlexClient",
    "SemanticScholarClient",
    "get_arxiv_client",
    "get_openalex_client",
    "get_s2_client",
]
