"""Semantic Scholar API client with graceful fallback."""

import logging
from typing import List, Optional

import httpx

from ..config import get_settings
from ..features.processing.sanitizer import sanitize_abstract, sanitize_title
from ..models.paper import Paper
from .base_client import BaseHTTPClient, rate_limited

logger = logging.getLogger(__name__)


class SemanticScholarClient(BaseHTTPClient):
    """
    Semantic Scholar API client.

    Fetches papers from Semantic Scholar with graceful fallback
    when API is unavailable.
    """

    def __init__(self):
        """Initialize S2 client with config settings."""
        settings = get_settings()
        self.api_key = settings.s2_api_key
        super().__init__(
            base_url=settings.s2_base,
            timeout=30.0,
            max_retries=3,
            cache_ttl=3600,
        )
        self._is_available: Optional[bool] = None

    async def check_availability(self) -> bool:
        """
        Check if Semantic Scholar API is available.

        Returns:
            bool: True if API is available, False otherwise

        Example:
            >>> client = SemanticScholarClient()
            >>> if await client.check_availability():
            ...     papers = await client.search("query")
        """
        # Return cached availability status if already checked
        if self._is_available is not None:
            return self._is_available

        logger.info("Checking Semantic Scholar API availability...")

        try:
            # Try a simple search with minimal results
            # S2 doesn't have a dedicated health endpoint
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.base_url}",
                    params={"query": "test", "limit": 1},
                    headers=self._get_headers(),
                    timeout=5.0,
                )
                self._is_available = response.status_code == 200
                logger.info(f"S2 API available: {self._is_available}")

        except Exception as e:
            logger.warning(f"S2 API unavailable: {e}")
            self._is_available = False

        return self._is_available

    def _get_headers(self) -> dict:
        """
        Get HTTP headers including API key if available.

        Returns:
            dict: HTTP headers
        """
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    @rate_limited(max_calls=10, period_seconds=60)  # S2 rate limit
    async def search(
        self,
        query: str,
        max_results: int = 50,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> List[Paper]:
        """
        Search Semantic Scholar for papers.

        Returns empty list if API is unavailable (graceful fallback).

        Args:
            query: Search query
            max_results: Maximum number of results
            year_from: Filter papers from this year onwards
            year_to: Filter papers up to this year

        Returns:
            List[Paper]: List of papers from S2 (empty if unavailable)

        Example:
            >>> client = SemanticScholarClient()
            >>> papers = await client.search("agentic retrieval", max_results=20)
        """
        # Check availability first
        if not await self.check_availability():
            logger.warning("S2 API unavailable, returning empty results")
            return []

        logger.info(
            f"Searching Semantic Scholar: query='{query}', "
            f"max_results={max_results}, years=[{year_from}, {year_to}]"
        )

        # Build query parameters
        params = {
            "query": query,
            "limit": max_results,
            "fields": "paperId,title,abstract,year,url,citationCount",
        }

        # Add year filter if specified
        if year_from is not None or year_to is not None:
            year_filter = self._build_year_filter(year_from, year_to)
            if year_filter:
                params["year"] = year_filter

        try:
            # Fetch from S2 API
            response = await self.get(
                "",
                params=params,
                headers=self._get_headers(),
                use_cache=True,
            )
            data = response.json()

            # Parse response
            papers = self._parse_s2_response(data)

            logger.info(f"Found {len(papers)} papers from Semantic Scholar")
            return papers

        except Exception as e:
            logger.error(f"S2 search failed: {e}")
            # Graceful fallback: return empty list
            logger.warning("Falling back to empty results")
            return []

    def _build_year_filter(
        self, year_from: Optional[int], year_to: Optional[int]
    ) -> Optional[str]:
        """
        Build year filter string for S2 API.

        Args:
            year_from: From year
            year_to: To year

        Returns:
            Optional[str]: Year filter string (e.g., "2020-2024")
        """
        if year_from is not None and year_to is not None:
            return f"{year_from}-{year_to}"
        elif year_from is not None:
            return f"{year_from}-"
        elif year_to is not None:
            return f"-{year_to}"
        return None

    def _parse_s2_response(self, data: dict) -> List[Paper]:
        """
        Parse Semantic Scholar JSON response.

        Args:
            data: JSON response from S2

        Returns:
            List[Paper]: Parsed papers
        """
        papers = []

        # S2 response format: {"data": [{"paperId": "...", ...}]}
        if "data" not in data:
            logger.warning("No 'data' field in S2 response")
            return papers

        for item in data["data"]:
            paper = self._parse_paper(item)
            if paper:
                papers.append(paper)

        return papers

    def _parse_paper(self, item: dict) -> Optional[Paper]:
        """
        Parse a single S2 paper item.

        Args:
            item: Paper JSON object

        Returns:
            Optional[Paper]: Parsed paper or None if parsing fails
        """
        try:
            paper_id = item.get("paperId")
            if not paper_id:
                logger.warning("Paper missing paperId, skipping")
                return None

            # Sanitize title and abstract to remove XML/HTML artifacts
            raw_title = (item.get("title") or "").strip()
            title = sanitize_title(raw_title)
            raw_abstract = (item.get("abstract") or "").strip()
            abstract = sanitize_abstract(raw_abstract)

            # Handle missing title or abstract
            if not title or not abstract:
                # Skip papers without title/abstract as they're needed
                logger.debug(f"Skipping paper without title or abstract: {paper_id}")
                return None

            year = item.get("year")
            url = item.get("url") or f"https://www.semanticscholar.org/paper/{paper_id}"
            citations = item.get("citationCount")

            paper = Paper(
                paper_id=f"s2:{paper_id}",
                title=title,
                abstract=abstract,
                year=year,
                url=url,
                citations=citations,
                source="s2",
            )

            return paper

        except Exception as e:
            logger.warning(f"Failed to parse S2 paper: {e}")
            return None

    def get_status_message(self) -> str:
        """
        Get human-readable status message for UI display.

        Returns:
            str: Status message

        Example:
            >>> client = SemanticScholarClient()
            >>> await client.check_availability()
            >>> print(client.get_status_message())
            "Available"
        """
        if self._is_available is None:
            return "Not checked"
        elif self._is_available:
            return "Available"
        else:
            return "Unavailable - using arXiv only"


def get_s2_client() -> SemanticScholarClient:
    """
    Get Semantic Scholar client instance.

    Returns:
        SemanticScholarClient: S2 client instance

    Example:
        >>> client = get_s2_client()
        >>> papers = await client.search("deep learning")
    """
    return SemanticScholarClient()
