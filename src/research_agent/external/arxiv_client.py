"""arXiv API client with XML parsing."""

import logging
import xml.etree.ElementTree as ET
from typing import List, Optional

from ..config import get_settings
from ..features.processing.sanitizer import sanitize_abstract, sanitize_title
from ..models.paper import Paper
from .base_client import BaseHTTPClient, rate_limited

logger = logging.getLogger(__name__)

# arXiv API namespace
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


class ArxivClient(BaseHTTPClient):
    """
    arXiv API client.

    Fetches and parses papers from arXiv using their Atom feed API.
    """

    def __init__(self):
        """Initialize arXiv client with config settings."""
        settings = get_settings()
        super().__init__(
            base_url=settings.arxiv_base,
            timeout=30.0,
            max_retries=3,
            cache_ttl=3600,  # Cache for 1 hour
        )

    @rate_limited(max_calls=1, period_seconds=3)  # arXiv rate limit: 1 req/3s
    async def search(
        self,
        query: str,
        max_results: int = 50,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> List[Paper]:
        """
        Search arXiv for papers.

        Args:
            query: Search query
            max_results: Maximum number of results
            year_from: Filter papers from this year onwards
            year_to: Filter papers up to this year

        Returns:
            List[Paper]: List of papers from arXiv

        Example:
            >>> client = ArxivClient()
            >>> papers = await client.search("agentic retrieval", max_results=20)
        """
        logger.info(
            f"Searching arXiv: query='{query}', max_results={max_results}, "
            f"years=[{year_from}, {year_to}]"
        )

        # Build arXiv query
        arxiv_query = self._build_query(query, year_from, year_to)

        # Query parameters
        params = {
            "search_query": arxiv_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }

        try:
            # Fetch from arXiv API
            response = await self.get("", params=params)
            xml_content = response.text

            # Parse XML
            papers = self._parse_arxiv_xml(xml_content)

            logger.info(f"Found {len(papers)} papers from arXiv")
            return papers

        except Exception as e:
            logger.error(f"arXiv search failed: {e}")
            raise

    def _build_query(
        self, query: str, year_from: Optional[int], year_to: Optional[int]
    ) -> str:
        """
        Build arXiv query string.

        Args:
            query: User query
            year_from: From year
            year_to: To year

        Returns:
            str: arXiv query string
        """
        # Search in all fields (title, abstract, authors, etc.)
        # Don't URL encode here - httpx will handle it
        arxiv_query = f"all:{query}"

        # Add year filters if specified
        # Note: arXiv doesn't support direct year filtering,
        # so we'll filter after parsing
        # This is a limitation of arXiv API

        return arxiv_query

    def _parse_arxiv_xml(self, xml_content: str) -> List[Paper]:
        """
        Parse arXiv Atom feed XML.

        Args:
            xml_content: XML response from arXiv

        Returns:
            List[Paper]: Parsed papers
        """
        papers = []

        try:
            root = ET.fromstring(xml_content)

            # Find all entry elements
            for entry in root.findall("atom:entry", ARXIV_NS):
                paper = self._parse_entry(entry)
                if paper:
                    papers.append(paper)

        except ET.ParseError as e:
            logger.error(f"Failed to parse arXiv XML: {e}")
            raise

        return papers

    def _parse_entry(self, entry: ET.Element) -> Optional[Paper]:
        """
        Parse a single arXiv entry.

        Args:
            entry: XML entry element

        Returns:
            Optional[Paper]: Parsed paper or None if parsing fails
        """
        try:
            # Extract arXiv ID from <id> tag
            id_elem = entry.find("atom:id", ARXIV_NS)
            if id_elem is None or not id_elem.text:
                logger.warning("Entry missing ID, skipping")
                return None

            # arXiv ID format: http://arxiv.org/abs/2401.12345v1
            # Extract: 2401.12345
            arxiv_id = id_elem.text.split("/abs/")[-1]
            # Remove version suffix if present (v1, v2, etc.)
            if "v" in arxiv_id:
                arxiv_id = arxiv_id.split("v")[0]

            # Title (sanitize to remove any XML artifacts)
            title_elem = entry.find("atom:title", ARXIV_NS)
            raw_title = title_elem.text.strip() if title_elem is not None else ""
            title = sanitize_title(raw_title)

            # Abstract (sanitize to remove any XML/MathML artifacts)
            summary_elem = entry.find("atom:summary", ARXIV_NS)
            raw_abstract = summary_elem.text.strip() if summary_elem is not None else ""
            abstract = sanitize_abstract(raw_abstract)

            # Published date
            published_elem = entry.find("atom:published", ARXIV_NS)
            year = None
            if published_elem is not None and published_elem.text:
                # Format: 2024-01-15T00:00:00Z
                year_str = published_elem.text.split("-")[0]
                try:
                    year = int(year_str)
                except ValueError:
                    pass

            # URL
            url = id_elem.text if id_elem is not None else None

            # arXiv doesn't provide citation counts
            citations = None

            # Create Paper object
            paper = Paper(
                paper_id=f"arxiv:{arxiv_id}",
                title=title,
                abstract=abstract,
                year=year,
                url=url,
                citations=citations,
                source="arxiv",
            )

            return paper

        except Exception as e:
            logger.warning(f"Failed to parse entry: {e}")
            return None

    def filter_by_year(
        self,
        papers: List[Paper],
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> List[Paper]:
        """
        Filter papers by year range.

        Args:
            papers: List of papers
            year_from: Minimum year (inclusive)
            year_to: Maximum year (inclusive)

        Returns:
            List[Paper]: Filtered papers
        """
        if year_from is None and year_to is None:
            return papers

        filtered = []
        for paper in papers:
            if paper.year is None:
                continue

            if year_from is not None and paper.year < year_from:
                continue

            if year_to is not None and paper.year > year_to:
                continue

            filtered.append(paper)

        logger.info(
            f"Filtered {len(papers)} papers to {len(filtered)} papers "
            f"(years: {year_from}-{year_to})"
        )
        return filtered


def get_arxiv_client() -> ArxivClient:
    """
    Get arXiv client instance.

    Returns:
        ArxivClient: arXiv client instance

    Example:
        >>> client = get_arxiv_client()
        >>> papers = await client.search("machine learning")
    """
    return ArxivClient()
