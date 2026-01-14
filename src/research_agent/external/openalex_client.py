"""OpenAlex API client - free, no API key required."""

import logging
from typing import Dict, List, Optional

import httpx

from ..config import get_settings
from ..features.processing.sanitizer import sanitize_abstract, sanitize_title
from ..models.paper import Paper
from .base_client import BaseHTTPClient, rate_limited

logger = logging.getLogger(__name__)


class OpenAlexClient(BaseHTTPClient):
    """
    OpenAlex API client.

    Fetches papers from OpenAlex with citation data.
    No API key required - completely free and open.
    """

    def __init__(self):
        """Initialize OpenAlex client with config settings."""
        settings = get_settings()
        super().__init__(
            base_url=settings.openalex_base,
            timeout=30.0,
            max_retries=3,
            cache_ttl=3600,
        )
        self._is_available: Optional[bool] = None

    async def check_availability(self) -> bool:
        """
        Check if OpenAlex API is available.

        Returns:
            bool: True if API is available, False otherwise

        Example:
            >>> client = OpenAlexClient()
            >>> if await client.check_availability():
            ...     papers = await client.search("query")
        """
        if self._is_available is not None:
            return self._is_available

        logger.info("Checking OpenAlex API availability...")

        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    self.base_url,
                    params={"search": "test", "per_page": 1},
                    timeout=5.0,
                )
                self._is_available = response.status_code == 200
                logger.info(f"OpenAlex API available: {self._is_available}")

        except Exception as e:
            logger.warning(f"OpenAlex API unavailable: {e}")
            self._is_available = False

        return self._is_available

    @rate_limited(max_calls=1, period_seconds=1)  # 1 req/sec default pool
    async def search(
        self,
        query: str,
        max_results: int = 50,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> List[Paper]:
        """
        Search OpenAlex for papers.

        Returns empty list if API is unavailable (graceful fallback).

        Args:
            query: Search query
            max_results: Maximum number of results (max 200 per request)
            year_from: Filter papers from this year onwards
            year_to: Filter papers up to this year

        Returns:
            List[Paper]: List of papers from OpenAlex (empty if unavailable)

        Example:
            >>> client = OpenAlexClient()
            >>> papers = await client.search("machine learning", max_results=20)
        """
        if not await self.check_availability():
            logger.warning("OpenAlex API unavailable, returning empty results")
            return []

        logger.info(
            f"Searching OpenAlex: query='{query}', "
            f"max_results={max_results}, years=[{year_from}, {year_to}]"
        )

        # Build query parameters
        params = {
            "search": query,
            "per_page": min(max_results, 200),  # OpenAlex max is 200
            "select": "id,title,abstract_inverted_index,publication_year,doi,cited_by_count",
        }

        # Add year filter if specified
        year_filter = self._build_year_filter(year_from, year_to)
        if year_filter:
            params["filter"] = year_filter

        try:
            response = await self.get(
                "",
                params=params,
                use_cache=True,
            )
            data = response.json()

            papers = self._parse_openalex_response(data)

            logger.info(f"Found {len(papers)} papers from OpenAlex")
            return papers

        except Exception as e:
            logger.error(f"OpenAlex search failed: {e}")
            logger.warning("Falling back to empty results")
            return []

    def _build_year_filter(self, year_from: Optional[int], year_to: Optional[int]) -> Optional[str]:
        """
        Build year filter string for OpenAlex API.

        Args:
            year_from: From year
            year_to: To year

        Returns:
            Optional[str]: Year filter string (e.g., "publication_year:2020-2024")
        """
        if year_from is not None and year_to is not None:
            return f"publication_year:{year_from}-{year_to}"
        elif year_from is not None:
            return f"publication_year:>={year_from}"
        elif year_to is not None:
            return f"publication_year:<={year_to}"
        return None

    def _parse_openalex_response(self, data: dict) -> List[Paper]:
        """
        Parse OpenAlex JSON response.

        Args:
            data: JSON response from OpenAlex

        Returns:
            List[Paper]: Parsed papers
        """
        papers: list[Paper] = []

        # OpenAlex response format: {"results": [{...}, ...]}
        results = data.get("results", [])
        if not results:
            logger.warning("No 'results' field in OpenAlex response")
            return papers

        for item in results:
            paper = self._parse_paper(item)
            if paper:
                papers.append(paper)

        return papers

    def _parse_paper(self, item: dict) -> Optional[Paper]:
        """
        Parse a single OpenAlex paper item.

        Args:
            item: Paper JSON object

        Returns:
            Optional[Paper]: Parsed paper or None if parsing fails
        """
        try:
            # OpenAlex IDs look like "https://openalex.org/W1234567890"
            full_id = item.get("id", "")
            paper_id = full_id.split("/")[-1] if full_id else None

            if not paper_id:
                logger.warning("Paper missing id, skipping")
                return None

            # Sanitize title to remove XML/HTML artifacts
            raw_title = (item.get("title") or "").strip()
            title = sanitize_title(raw_title)

            # Reconstruct and sanitize abstract from inverted index
            abstract_inverted = item.get("abstract_inverted_index")
            raw_abstract = (
                self._reconstruct_abstract(abstract_inverted) if abstract_inverted else ""
            )
            abstract = sanitize_abstract(raw_abstract)

            # Skip papers without title or abstract
            if not title or not abstract:
                logger.debug(f"Skipping paper without title or abstract: {paper_id}")
                return None

            year = item.get("publication_year")
            doi = item.get("doi")
            # Handle DOI - OpenAlex may return full URL or just the DOI
            if doi:
                if doi.startswith("https://"):
                    url = doi
                else:
                    url = f"https://doi.org/{doi}"
            else:
                url = f"https://openalex.org/{paper_id}"
            citations = item.get("cited_by_count")

            paper = Paper(
                paper_id=f"openalex:{paper_id}",
                title=title,
                abstract=abstract,
                year=year,
                url=url,
                citations=citations,
                source="openalex",
            )

            return paper

        except Exception as e:
            logger.warning(f"Failed to parse OpenAlex paper: {e}")
            return None

    def _reconstruct_abstract(self, inverted_index: Dict[str, List[int]]) -> str:
        """
        Reconstruct abstract from OpenAlex inverted index format.

        OpenAlex stores abstracts as {"word": [positions], ...}
        where positions are 0-indexed word positions.

        Args:
            inverted_index: Dict mapping words to their positions

        Returns:
            str: Reconstructed abstract text

        Example:
            >>> idx = {"Machine": [0], "learning": [1], "is": [2], "great": [3]}
            >>> _reconstruct_abstract(idx)
            "Machine learning is great"
        """
        if not inverted_index:
            return ""

        try:
            # Build list of (position, word) tuples
            position_word_pairs = []
            for word, positions in inverted_index.items():
                for pos in positions:
                    position_word_pairs.append((pos, word))

            # Sort by position and join words
            position_word_pairs.sort(key=lambda x: x[0])
            abstract = " ".join(word for _, word in position_word_pairs)

            return abstract

        except Exception as e:
            logger.warning(f"Failed to reconstruct abstract: {e}")
            return ""

    def get_status_message(self) -> str:
        """
        Get human-readable status message for UI display.

        Returns:
            str: Status message

        Example:
            >>> client = OpenAlexClient()
            >>> await client.check_availability()
            >>> print(client.get_status_message())
            "Available"
        """
        if self._is_available is None:
            return "Not checked"
        elif self._is_available:
            return "Available"
        else:
            return "Unavailable"


def get_openalex_client() -> OpenAlexClient:
    """
    Get OpenAlex client instance.

    Returns:
        OpenAlexClient: OpenAlex client instance

    Example:
        >>> client = get_openalex_client()
        >>> papers = await client.search("deep learning")
    """
    return OpenAlexClient()
