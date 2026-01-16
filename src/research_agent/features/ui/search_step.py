"""Step 1: Search functionality for Gradio UI."""

import logging
from datetime import datetime
from typing import Any, Tuple

import gradio as gr
import pandas as pd

from ...embeddings import get_vector_store
from ...external import get_arxiv_client, get_openalex_client, get_s2_client
from ...features.processing import process_paper_pipeline
from .base import get_source_status_message, wizard_state

logger = logging.getLogger(__name__)


async def search_papers_wizard(
    query: str, year_min: int, year_max: int, limit: int
) -> Tuple[str, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Search for papers and update wizard state.

    Pipeline: Fetch → Normalize → Dedup → Filter (year) → Limit

    Returns:
        Tuple of (status_md, results_df, loading_update, empty_state_update,
                  next_btn_update, source_status_md)
    """
    try:
        raw_papers = []
        now = datetime.now().strftime("%H:%M:%S")

        # Fetch from arXiv
        try:
            arxiv_client = get_arxiv_client()
            arxiv_papers = await arxiv_client.search(
                query=query,
                max_results=limit * 2,
                year_from=None,
                year_to=None,
            )
            raw_papers.extend(arxiv_papers)
            logger.info(f"Found {len(arxiv_papers)} papers from arXiv (before filtering)")
            wizard_state["source_status"]["arxiv"] = {
                "available": True,
                "last_check": now,
                "error": None,
            }
        except Exception as e:
            logger.error(f"arXiv search failed: {e}")
            gr.Warning(f"⚠️ arXiv search failed: {str(e)}")
            wizard_state["source_status"]["arxiv"] = {
                "available": False,
                "last_check": now,
                "error": str(e),
            }

        # Fetch from OpenAlex (primary) with S2 fallback
        citation_papers = []
        openalex_succeeded = False

        try:
            openalex_client = get_openalex_client()
            openalex_papers = await openalex_client.search(
                query=query,
                max_results=limit * 2,
                year_from=year_min,
                year_to=year_max,
            )

            openalex_available = openalex_client._is_available
            if openalex_available and len(openalex_papers) > 0:
                citation_papers = openalex_papers
                openalex_succeeded = True
                wizard_state["source_status"]["openalex"] = {
                    "available": True,
                    "last_check": now,
                    "error": None,
                }
                logger.info(f"Found {len(openalex_papers)} papers from OpenAlex")
            elif openalex_available is False:
                wizard_state["source_status"]["openalex"] = {
                    "available": False,
                    "last_check": now,
                    "error": "API unavailable",
                }
                logger.warning("OpenAlex API unavailable, trying S2 fallback")
            else:
                wizard_state["source_status"]["openalex"] = {
                    "available": True,
                    "last_check": now,
                    "error": None,
                    "note": "No matching papers found",
                }
        except Exception as e:
            logger.error(f"OpenAlex search failed: {e}")
            wizard_state["source_status"]["openalex"] = {
                "available": False,
                "last_check": now,
                "error": str(e),
            }

        # Try S2 as fallback if OpenAlex didn't return results
        if not openalex_succeeded:
            try:
                s2_client = get_s2_client()
                s2_papers = await s2_client.search(
                    query=query,
                    max_results=limit * 2,
                    year_from=year_min,
                    year_to=year_max,
                )

                s2_available = s2_client._is_available
                if s2_available and len(s2_papers) > 0:
                    citation_papers = s2_papers
                    wizard_state["source_status"]["s2"] = {
                        "available": True,
                        "last_check": now,
                        "error": None,
                    }
                    logger.info(f"Found {len(s2_papers)} papers from S2 (fallback)")
                elif s2_available is False:
                    gr.Warning(
                        "⚠️ Both OpenAlex and Semantic Scholar unavailable. "
                        "Results are from arXiv only (no citation data)."
                    )
                    wizard_state["source_status"]["s2"] = {
                        "available": False,
                        "last_check": now,
                        "error": "API unavailable or rate limited",
                    }
                else:
                    wizard_state["source_status"]["s2"] = {
                        "available": True,
                        "last_check": now,
                        "error": None,
                        "note": "No matching papers found",
                    }
            except Exception as e:
                logger.error(f"S2 fallback failed: {e}")
                wizard_state["source_status"]["s2"] = {
                    "available": False,
                    "last_check": now,
                    "error": str(e),
                }
        else:
            wizard_state["source_status"]["s2"] = {
                "available": True,
                "last_check": None,
                "error": None,
                "note": "Not used (OpenAlex succeeded)",
            }

        raw_papers.extend(citation_papers)

        if not raw_papers:
            gr.Warning("⚠️ No papers found. Try different keywords or expand year range.")
            return (
                "### 🔍 No papers found\n\n"
                "**Try these suggestions:**\n"
                "- Broaden your query (use fewer specific terms)\n"
                "- Expand year range\n"
                "- Check if Semantic Scholar API is available",
                pd.DataFrame(),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                get_source_status_message(),
            )

        # Apply processing pipeline: Dedup → Filter → Limit
        papers = process_paper_pipeline(
            raw_papers,
            year_min=year_min,
            year_max=year_max,
            limit=limit,
        )

        logger.info(f"Pipeline complete: {len(raw_papers)} raw → {len(papers)} final papers")

        if not papers:
            gr.Warning(
                f"⚠️ No papers remaining after filtering. "
                f"Try expanding year range beyond {year_min}-{year_max}."
            )
            return (
                f"### 🔍 No papers in year range {year_min}-{year_max}\n\n"
                "**Try these suggestions:**\n"
                "- Expand year range\n"
                "- Use different keywords\n"
                f"- Note: Found {len(raw_papers)} papers total, but none in specified range",
                pd.DataFrame(),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                get_source_status_message(),
            )

        # Store in vector DB
        vector_store = get_vector_store()
        metadatas = []
        for p in papers:
            metadata: dict[str, Any] = {
                "title": p.title,
                "abstract": p.abstract,
                "source": p.source,
            }
            if p.year is not None:
                metadata["year"] = p.year
            if p.url is not None:
                metadata["url"] = p.url
            if p.citations is not None:
                metadata["citations"] = p.citations
            metadatas.append(metadata)

        vector_store.add_papers(
            [p.paper_id for p in papers],
            [p.abstract for p in papers],
            metadatas,
        )

        # Update wizard state
        wizard_state["papers"] = papers
        wizard_state["query"] = query
        wizard_state["year_min"] = year_min
        wizard_state["year_max"] = year_max
        wizard_state["limit"] = limit
        wizard_state["can_proceed"] = True
        if 1 not in wizard_state["completed_steps"]:
            wizard_state["completed_steps"].append(1)

        # Create DataFrame
        df = pd.DataFrame(
            [
                {
                    "ID": p.paper_id,
                    "Title": p.title[:80] + "..." if len(p.title) > 80 else p.title,
                    "Year": p.year or "N/A",
                    "Citations": p.citations if p.citations is not None else "N/A",
                    "Source": p.source,
                }
                for p in papers
            ]
        )

        # Count papers by source
        arxiv_count = sum(1 for p in papers if p.source == "arxiv")
        openalex_count = sum(1 for p in papers if p.source == "openalex")
        s2_count = sum(1 for p in papers if p.source == "s2")

        source_parts = [f"{arxiv_count} arXiv"]
        if openalex_count > 0:
            source_parts.append(f"{openalex_count} OpenAlex")
        if s2_count > 0:
            source_parts.append(f"{s2_count} Semantic Scholar")

        citation_count = openalex_count + s2_count
        if citation_count == 0:
            source_parts.append("(no citation sources - see status)")

        source_breakdown = "Sources: " + ", ".join(source_parts)

        gr.Info(f"✅ Found {len(papers)} papers! ({source_breakdown})")

        return (
            f"### ✅ Found {len(papers)} papers\n\n{source_breakdown}\n\n"
            "Ready to proceed to ranking.",
            df,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            get_source_status_message(),
        )

    except Exception as e:
        logger.exception(f"Search failed: {e}")
        gr.Warning(f"⚠️ Search failed: {str(e)}")
        return (
            f"### ❌ Error\n\n{str(e)}",
            pd.DataFrame(),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            get_source_status_message(),
        )
