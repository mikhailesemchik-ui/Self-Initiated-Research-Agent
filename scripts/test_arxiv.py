"""Quick test of arXiv client."""

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from research_agent.external import ArxivClient

logging.basicConfig(level=logging.INFO)


async def main():
    """Test arXiv client."""
    print("Testing arXiv client...")

    client = ArxivClient()

    # Search for a few papers
    papers = await client.search("machine learning", max_results=3)

    print(f"\nFound {len(papers)} papers:")
    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title}")
        print(f"   ID: {paper.paper_id}")
        print(f"   Year: {paper.year}")
        print(f"   Abstract: {paper.abstract[:100]}...")

    print("\narXiv client test completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
