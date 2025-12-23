"""Gradio UI for Research Agent - Wizard Flow.

This is the main application that combines all features into a user-friendly wizard interface.
"""

import logging
from typing import Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd

from .embeddings import get_vector_store
from .external import get_arxiv_client, get_openalex_client, get_s2_client
from .features.agent import generate_clarifying_questions, refine_query
from .features.clustering import get_clusterer
from .features.export.csv_exporter import export_scored_papers_to_csv
from .features.export.markdown_exporter import export_synthesis_to_markdown
from .features.export.pdf_exporter import export_synthesis_to_pdf
from .features.processing import process_paper_pipeline
from .features.ranking import get_scorer
from .features.synthesis import find_research_gaps, generate_synthesis
from .models.paper import Paper

logger = logging.getLogger(__name__)

# Wizard state
wizard_state = {
    "current_step": 1,  # 1-4
    "completed_steps": [],  # List of completed step numbers
    "can_proceed": False,  # Can user proceed to next step?
    "papers": [],
    "scored_papers": [],
    "clusters": [],
    "synthesis": "",
    "gaps": "",
    "clarifying_questions": [],
    "query": "",
    "saved_searches": {},  # User-defined search presets
    "run_history": [],  # History of completed research runs
    "settings": {  # Application settings
        "embeddings_model": "BAAI/bge-small-en-v1.5",
        "default_top_k": 30,
        "cluster_min": 2,
        "cluster_max": 10,
        "default_year_min": 2020,
        "default_year_max": 2024,
    },
    # P2-13 fix: Source availability tracking
    "source_status": {
        "arxiv": {"available": True, "last_check": None, "error": None},
        "openalex": {"available": True, "last_check": None, "error": None},
        "s2": {"available": True, "last_check": None, "error": None},
    },
}

# Ranking presets for quick weight adjustment
RANKING_PRESETS = {
    "Balanced": {
        "relevance": 0.6,
        "recency": 0.2,
        "citations": 0.2,
        "description": "Equal consideration of all factors with emphasis on relevance",
    },
    "Freshness": {
        "relevance": 0.4,
        "recency": 0.5,
        "citations": 0.1,
        "description": "Prioritize recent publications over citations",
    },
    "Academic": {
        "relevance": 0.3,
        "recency": 0.2,
        "citations": 0.5,
        "description": "Emphasize highly-cited, influential papers",
    },
    "Exploratory": {
        "relevance": 0.5,
        "recency": 0.3,
        "citations": 0.2,
        "description": "Balance relevance with discovering newer work",
    },
}


def apply_ranking_preset(preset_name: str) -> Tuple[float, float, float, str]:
    """Apply a ranking preset and return slider values."""
    if preset_name not in RANKING_PRESETS:
        return (0.6, 0.2, 0.2, "")

    preset = RANKING_PRESETS[preset_name]
    message = f"✅ Applied **{preset_name}** preset: {preset['description']}"

    return (
        preset["relevance"],
        preset["recency"],
        preset["citations"],
        message,
    )


def save_search_preset(
    preset_name: str,
    query: str,
    year_min: int,
    year_max: int,
    limit: int,
    weight_rel: float,
    weight_recency: float,
    weight_cite: float,
) -> Tuple[Dict, str]:
    """
    Save current search and ranking configuration as a preset.

    P1-12 fix: Now saves full state including ranking weights.

    Args:
        preset_name: Name for the preset
        query: Search query
        year_min: Minimum year
        year_max: Maximum year
        limit: Max papers limit
        weight_rel: Relevance weight
        weight_recency: Recency weight
        weight_cite: Citation weight

    Returns:
        Tuple of (dropdown update, status message)
    """
    if not preset_name or not preset_name.strip():
        return (
            gr.update(),
            "⚠️ Please enter a name for your search preset.",
        )

    preset_name = preset_name.strip()

    # P1-12 fix: Save full state including weights
    wizard_state["saved_searches"][preset_name] = {
        "query": query,
        "year_min": int(year_min),
        "year_max": int(year_max),
        "limit": int(limit),
        "weight_rel": float(weight_rel),
        "weight_recency": float(weight_recency),
        "weight_cite": float(weight_cite),
    }

    # Update dropdown choices
    choices = list(wizard_state["saved_searches"].keys())

    gr.Info(f"✅ Saved search preset: {preset_name}")

    return (
        gr.update(choices=choices, value=preset_name),
        f"✅ Saved **{preset_name}** ({len(choices)} total presets)",
    )


def load_search_preset(
    preset_name: str,
) -> Tuple[str, int, int, int, float, float, float, str]:
    """
    Load a saved search preset.

    P1-12 fix: Now restores full state including ranking weights.

    Args:
        preset_name: Name of preset to load

    Returns:
        Tuple of (query, year_min, year_max, limit, weight_rel,
                  weight_recency, weight_cite, status_message)
    """
    if not preset_name or preset_name not in wizard_state["saved_searches"]:
        # Return defaults
        return ("", 2020, 2024, 50, 0.6, 0.2, 0.2, "")

    preset = wizard_state["saved_searches"][preset_name]

    gr.Info(f"✅ Loaded preset: {preset_name}")

    return (
        preset["query"],
        preset["year_min"],
        preset["year_max"],
        preset["limit"],
        preset.get("weight_rel", 0.6),  # Default for old presets
        preset.get("weight_recency", 0.2),
        preset.get("weight_cite", 0.2),
        f"✅ Loaded **{preset_name}**",
    )


def save_run_to_history() -> None:
    """Save current research run to history."""
    from datetime import datetime

    run_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query": wizard_state.get("query", ""),
        "papers_found": len(wizard_state.get("papers", [])),
        "papers_ranked": len(wizard_state.get("scored_papers", [])),
        "clusters_found": len(wizard_state.get("clusters", [])),
        "synthesis_preview": wizard_state.get("synthesis", "")[:200] + "..."
        if len(wizard_state.get("synthesis", "")) > 200
        else wizard_state.get("synthesis", ""),
    }

    wizard_state["run_history"].insert(0, run_entry)  # Most recent first

    # Keep only last 10 runs
    if len(wizard_state["run_history"]) > 10:
        wizard_state["run_history"] = wizard_state["run_history"][:10]


def display_run_history() -> str:
    """Display run history as formatted markdown."""
    history = wizard_state.get("run_history", [])

    if not history:
        return "### 📜 No Run History\n\nComplete a research run (through Step 4) to see your history here."

    history_text = f"### 📜 Run History\n\n**{len(history)} recent research runs:**\n\n"

    for i, run in enumerate(history, 1):
        history_text += f"---\n\n"
        history_text += f"#### Run {i}: {run['query']}\n"
        history_text += f"📅 **{run['timestamp']}**\n\n"
        history_text += f"- Papers found: **{run['papers_found']}**\n"
        history_text += f"- Papers ranked: **{run['papers_ranked']}**\n"
        history_text += f"- Clusters: **{run['clusters_found']}**\n"
        if run.get("synthesis_preview"):
            history_text += f"- Preview: *{run['synthesis_preview']}*\n"
        history_text += "\n"

    return history_text


def get_run_choices() -> List[str]:
    """Get list of run choices for diff comparison."""
    history = wizard_state.get("run_history", [])
    if not history:
        return []

    return [
        f"Run {i}: {run['query']} ({run['timestamp']})"
        for i, run in enumerate(history, 1)
    ]


def compare_runs(run1_index: str, run2_index: str) -> Tuple[str, str, str]:
    """Compare two research runs side-by-side."""
    import difflib

    history = wizard_state.get("run_history", [])

    if not run1_index or not run2_index:
        return (
            "### ⚠️ Select Two Runs\n\nPlease select two runs to compare.",
            "",
            "",
        )

    try:
        # Extract run indices from dropdown values
        idx1 = int(run1_index.split(":")[0].replace("Run ", "")) - 1
        idx2 = int(run2_index.split(":")[0].replace("Run ", "")) - 1

        if idx1 < 0 or idx1 >= len(history) or idx2 < 0 or idx2 >= len(history):
            return (
                "### ❌ Invalid Selection\n\nSelected runs are no longer available.",
                "",
                "",
            )

        run1 = history[idx1]
        run2 = history[idx2]

        # Create side-by-side comparison
        report1 = f"""### Run {idx1 + 1}: {run1['query']}
**{run1['timestamp']}**

**Papers:** {run1['papers_found']} found, {run1['papers_ranked']} ranked
**Clusters:** {run1['clusters_found']}

**Synthesis Preview:**
{run1.get('synthesis_preview', 'N/A')}
"""

        report2 = f"""### Run {idx2 + 1}: {run2['query']}
**{run2['timestamp']}**

**Papers:** {run2['papers_found']} found, {run2['papers_ranked']} ranked
**Clusters:** {run2['clusters_found']}

**Synthesis Preview:**
{run2.get('synthesis_preview', 'N/A')}
"""

        # Generate diff
        diff_lines = list(
            difflib.unified_diff(
                run1.get("synthesis_preview", "").split("\n"),
                run2.get("synthesis_preview", "").split("\n"),
                lineterm="",
                fromfile=f"Run {idx1 + 1}",
                tofile=f"Run {idx2 + 1}",
            )
        )

        if diff_lines:
            diff_text = "### 📊 Synthesis Diff\n\n```diff\n" + "\n".join(diff_lines) + "\n```"
        else:
            diff_text = "### ℹ️ No Differences\n\nThe synthesis previews are identical."

        return (diff_text, report1, report2)

    except Exception as e:
        logger.exception(f"Run comparison failed: {e}")
        return (
            f"### ❌ Comparison Error\n\n{str(e)}",
            "",
            "",
        )


def save_settings(
    embeddings_model: str,
    default_top_k: int,
    cluster_min: int,
    cluster_max: int,
    year_min: int,
    year_max: int,
) -> str:
    """Save application settings."""
    wizard_state["settings"].update(
        {
            "embeddings_model": embeddings_model,
            "default_top_k": int(default_top_k),
            "cluster_min": int(cluster_min),
            "cluster_max": int(cluster_max),
            "default_year_min": int(year_min),
            "default_year_max": int(year_max),
        }
    )

    gr.Info("✅ Settings saved successfully!")

    return f"""### ✅ Settings Saved

Current configuration:
- **Embeddings Model**: {embeddings_model}
- **Default Top-K Papers**: {default_top_k}
- **Cluster Range**: {cluster_min} - {cluster_max}
- **Default Year Range**: {year_min} - {year_max}

*Note: Some settings (like embeddings model) require app restart to take effect.*
"""


def load_current_settings() -> Tuple[str, int, int, int, int, int]:
    """Load current settings values."""
    settings = wizard_state.get("settings", {})
    return (
        settings.get("embeddings_model", "BAAI/bge-small-en-v1.5"),
        settings.get("default_top_k", 30),
        settings.get("cluster_min", 2),
        settings.get("cluster_max", 10),
        settings.get("default_year_min", 2020),
        settings.get("default_year_max", 2024),
    )


def get_step_status(step: int) -> str:
    """Get status icon for a step."""
    if step in wizard_state["completed_steps"]:
        return "✅"
    elif step == wizard_state["current_step"]:
        return "▶️"
    else:
        return "⏸️"


def update_progress_indicator() -> str:
    """Generate progress indicator markdown."""
    steps = [
        (1, "Search"),
        (2, "Rank & Cluster"),
        (3, "Review"),
        (4, "Report"),
    ]

    indicator = "### Progress\n\n"
    for num, name in steps:
        status = get_step_status(num)
        if num == wizard_state["current_step"]:
            indicator += f"**{status} Step {num}: {name}** | "
        else:
            indicator += f"{status} Step {num}: {name} | "

    return indicator.rstrip("| ")


def validate_step(step: int) -> bool:
    """Check if current step is complete and user can proceed."""
    if step == 1:
        return len(wizard_state.get("papers", [])) > 0
    elif step == 2:
        return (
            len(wizard_state.get("scored_papers", [])) > 0
            and len(wizard_state.get("clusters", [])) > 0
        )
    elif step == 3:
        return True  # Review step is always optional
    elif step == 4:
        return True  # Final step has no next
    return False


def validate_search_inputs(
    query: str, year_min: int, year_max: int
) -> Tuple[Dict, str]:
    """
    Validate search inputs and return button state + message.

    P0-6 fix: Disable search button when inputs are invalid.

    Args:
        query: Search query string
        year_min: Minimum year
        year_max: Maximum year

    Returns:
        Tuple of (button_update_dict, status_message)
    """
    # Check for empty query
    if not query or not query.strip():
        return (
            gr.update(interactive=False),
            "⚠️ **Please enter a search query**",
        )

    # Check for invalid year range
    if year_min > year_max:
        return (
            gr.update(interactive=False),
            f"⚠️ **Invalid year range**: Min ({year_min}) cannot be greater than Max ({year_max})",
        )

    # All validations passed
    return (
        gr.update(interactive=True),
        "✅ **Ready to search**",
    )


def show_paper_preview(evt: gr.SelectData) -> Tuple[Dict, str, Dict, Dict, Dict]:
    """
    Show paper preview when a row is selected in the results table.

    P1-9 fix: Wire up preview panel to show paper details on row click.

    Args:
        evt: Gradio SelectData event containing row index

    Returns:
        Tuple of (title_update, abstract_update, scores_update, link_update, visibility)
    """
    try:
        row_index = evt.index[0] if isinstance(evt.index, list) else evt.index
        papers = wizard_state.get("papers", [])

        if not papers or row_index >= len(papers):
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
            )

        paper = papers[row_index]

        # Build preview content
        title = paper.title
        abstract = paper.abstract or "No abstract available"

        # Check if we have scored version
        scored_papers = wizard_state.get("scored_papers", [])
        scores_md = ""
        if scored_papers and row_index < len(scored_papers):
            sp = scored_papers[row_index]
            scores_md = f"""### Scores
- **Relevance**: {sp.rel_score:.3f}
- **Recency**: {sp.recency_score:.3f}
- **Citations**: {sp.cite_score:.3f}
- **Total**: {sp.total_score:.3f}
"""

        link_md = f"[View Paper]({paper.url})" if paper.url else "No URL available"

        return (
            gr.update(value=title, visible=True),
            gr.update(value=abstract, visible=True),
            gr.update(value=scores_md, visible=bool(scores_md)),
            gr.update(value=link_md, visible=True),
        )

    except Exception as e:
        logger.exception(f"Failed to show preview: {e}")
        return (
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
        )


def get_source_status_message() -> str:
    """
    Generate a status message about source availability.

    P2-13 fix: Show banner when sources are unavailable.

    Returns:
        str: Status message markdown, empty if all sources available
    """
    status = wizard_state["source_status"]
    messages = []

    if not status["arxiv"]["available"]:
        check_time = status["arxiv"]["last_check"] or "unknown"
        messages.append(f"⚠️ arXiv unavailable (last check: {check_time})")

    # OpenAlex is primary source for citations
    openalex_available = status["openalex"]["available"]
    s2_available = status["s2"]["available"]

    if not openalex_available and not s2_available:
        # Both citation sources unavailable
        messages.append(
            "⚠️ **Citation sources unavailable**: Both OpenAlex and Semantic Scholar failed.\n\n"
            "   → Citation data will not be available for this search.\n"
            "   → Results are from arXiv only."
        )
    elif not openalex_available and s2_available:
        # OpenAlex failed but S2 worked (fallback succeeded)
        messages.append(
            "ℹ️ **Using Semantic Scholar fallback**: OpenAlex was unavailable.\n"
            "   → Citation data is from Semantic Scholar."
        )
    elif openalex_available:
        # OpenAlex worked - good, this is the primary source
        pass

    if messages:
        return "\n\n".join(messages)
    return ""


async def search_papers_wizard(
    query: str, year_min: int, year_max: int, limit: int
) -> Tuple[str, pd.DataFrame, Dict, str, Dict, str]:
    """Search for papers and update wizard state.

    Pipeline: Fetch → Normalize → Dedup → Filter (year) → Limit

    Returns:
        Tuple of (status_md, results_df, loading_update, empty_state_update,
                  next_btn_update, source_status_md)
    """
    from datetime import datetime

    try:
        # Show loading state
        loading_msg = "🔄 Fetching papers from arXiv and Semantic Scholar..."

        raw_papers = []
        now = datetime.now().strftime("%H:%M:%S")

        # Fetch from arXiv
        # Note: arXiv doesn't support native year filtering, so we fetch more
        # and filter post-hoc. We fetch 2x limit to account for dedup/filter.
        try:
            arxiv_client = get_arxiv_client()
            arxiv_papers = await arxiv_client.search(
                query=query,
                max_results=limit * 2,  # Fetch 2x to allow for dedup/filter
                year_from=None,  # Don't pass year filter (arXiv doesn't support it)
                year_to=None,
            )
            raw_papers.extend(arxiv_papers)
            logger.info(f"Found {len(arxiv_papers)} papers from arXiv (before filtering)")
            # P2-13 fix: Update source status
            wizard_state["source_status"]["arxiv"] = {
                "available": True,
                "last_check": now,
                "error": None,
            }
        except Exception as e:
            logger.error(f"arXiv search failed: {e}")
            gr.Warning(f"⚠️ arXiv search failed: {str(e)}")
            # P2-13 fix: Update source status
            wizard_state["source_status"]["arxiv"] = {
                "available": False,
                "last_check": now,
                "error": str(e),
            }

        # Fetch from OpenAlex (primary) with S2 fallback
        # OpenAlex is free, no API key required, and provides citation data
        citation_papers = []
        openalex_succeeded = False

        # Try OpenAlex first (primary source)
        try:
            openalex_client = get_openalex_client()
            openalex_papers = await openalex_client.search(
                query=query,
                max_results=limit * 2,  # Fetch 2x to allow for dedup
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
                # Available but no results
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
            # OpenAlex succeeded, mark S2 as not tried
            wizard_state["source_status"]["s2"] = {
                "available": True,  # Assume available (not tried)
                "last_check": None,
                "error": None,
                "note": "Not used (OpenAlex succeeded)",
            }

        # Add citation papers to raw_papers
        raw_papers.extend(citation_papers)

        if not raw_papers:
            gr.Warning("⚠️ No papers found. Try different keywords or expand year range.")
            return (
                "### 🔍 No papers found\n\n**Try these suggestions:**\n- Broaden your query (use fewer specific terms)\n- Expand year range\n- Check if Semantic Scholar API is available",
                pd.DataFrame(),
                gr.update(visible=False),  # Hide loading
                gr.update(visible=True),  # Show empty state
                gr.update(visible=False),  # Hide Next button
                get_source_status_message(),  # P2-13 fix
            )

        # Apply processing pipeline: Dedup → Filter → Limit
        papers = process_paper_pipeline(
            raw_papers,
            year_min=year_min,
            year_max=year_max,
            limit=limit,
        )

        logger.info(
            f"Pipeline complete: {len(raw_papers)} raw → {len(papers)} final papers"
        )

        if not papers:
            gr.Warning(
                "⚠️ No papers remaining after filtering. "
                f"Try expanding year range beyond {year_min}-{year_max}."
            )
            return (
                f"### 🔍 No papers in year range {year_min}-{year_max}\n\n"
                "**Try these suggestions:**\n"
                "- Expand year range\n"
                "- Use different keywords\n"
                f"- Note: Found {len(raw_papers)} papers total, but none in specified range",
                pd.DataFrame(),
                gr.update(visible=False),  # Hide loading
                gr.update(visible=True),  # Show empty state
                gr.update(visible=False),  # Hide Next button
                get_source_status_message(),  # P2-13 fix
            )

        # Store in vector DB
        vector_store = get_vector_store()
        metadatas = []
        for p in papers:
            metadata = {
                "title": p.title,
                "abstract": p.abstract,
                "source": p.source,
            }
            # Only add non-None values to avoid Chroma errors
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

        # Update wizard state with PROCESSED papers (filtered, deduped, limited)
        # This ensures rank/cluster operations work on clean data (P0-5 fix)
        wizard_state["papers"] = papers
        wizard_state["query"] = query
        # P1-11 fix: Store search params for export headers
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

        # Count papers by source for transparency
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
            f"### ✅ Found {len(papers)} papers\n\n{source_breakdown}\n\nReady to proceed to ranking.",
            df,
            gr.update(visible=False),  # Hide loading
            gr.update(visible=False),  # Hide empty state
            gr.update(visible=True),  # Show Next button
            get_source_status_message(),  # P2-13 fix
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
            get_source_status_message(),  # P2-13 fix
        )


async def rank_papers_wizard(
    weight_rel: float, weight_recency: float, weight_cite: float, k: int
) -> Tuple[str, pd.DataFrame, Dict]:
    """Rank papers and update wizard state."""
    try:
        papers = wizard_state.get("papers", [])
        query = wizard_state.get("query", "")

        if not papers:
            gr.Warning("⚠️ No papers to rank. Please complete Step 1 first.")
            return (
                "### ⚠️ No papers available\n\nPlease go back and search for papers first.",
                pd.DataFrame(),
                gr.update(visible=False),
            )

        scorer = get_scorer()
        scored_papers = scorer.score_papers(
            papers,
            query=query,
            weight_rel=weight_rel,
            weight_recency=weight_recency,
            weight_cite=weight_cite,
        )

        # Store scored papers (top k)
        wizard_state["scored_papers"] = scored_papers[:k]
        # P1-11 fix: Store ranking weights for export headers
        wizard_state["weight_rel"] = weight_rel
        wizard_state["weight_recency"] = weight_recency
        wizard_state["weight_cite"] = weight_cite

        # Create DataFrame with score breakdown
        df = pd.DataFrame(
            [
                {
                    "Rank": i + 1,
                    "Title": p.title[:60] + "..." if len(p.title) > 60 else p.title,
                    "Total Score": f"{p.total_score:.3f}",
                    "Relevance": f"{p.rel_score:.3f}",
                    "Recency": f"{p.recency_score:.3f}",
                    "Citations": f"{p.cite_score:.3f}",
                    "Year": p.year or "N/A",
                }
                for i, p in enumerate(scored_papers[:k])
            ]
        )

        # Bug 4 fix: Clarify message - scored all, selected top k for clustering/report
        gr.Info(f"✅ Scored all {len(scored_papers)} papers → Selected Top {k} for analysis")

        return (
            f"### ✅ Ranked Papers\n\n"
            f"Scored {len(scored_papers)} papers, **selected Top {k}** for clustering & report.\n\n"
            f"Weights: Relevance {weight_rel:.0%}, Recency {weight_recency:.0%}, Citations {weight_cite:.0%}",
            df,
            gr.update(visible=True),
        )

    except Exception as e:
        logger.exception(f"Ranking failed: {e}")
        gr.Warning(f"⚠️ Ranking failed: {str(e)}")
        return (
            f"### ❌ Error\n\n{str(e)}",
            pd.DataFrame(),
            gr.update(visible=False),
        )


async def cluster_papers_wizard(n_clusters: int) -> Tuple[str, Dict]:
    """Cluster papers and update wizard state."""
    try:
        # P0-3 fix: Use scored_papers (TopK subset) instead of all papers
        # Clustering should operate on the ranked subset, not all found papers
        scored_papers = wizard_state.get("scored_papers", [])
        query = wizard_state.get("query", "")

        if not scored_papers:
            gr.Warning("⚠️ No ranked papers to cluster. Please rank papers first.")
            return (
                "### ⚠️ No ranked papers available\n\nPlease click 'Rank Papers' first to score and select top papers.",
                gr.update(visible=False),
            )

        if len(scored_papers) < 3:
            gr.Warning("ℹ️ Not enough papers to cluster (minimum 3 required).")
            return (
                f"### ℹ️ Not enough papers\n\nClustering requires at least 3 papers. You have {len(scored_papers)}.",
                gr.update(visible=False),
            )

        clusterer = get_clusterer()
        paper_ids = [p.paper_id for p in scored_papers]
        clusters = clusterer.cluster_papers(
            paper_ids, query=query, n_clusters=n_clusters if n_clusters > 0 else None
        )

        wizard_state["clusters"] = clusters
        wizard_state["can_proceed"] = True
        if 2 not in wizard_state["completed_steps"]:
            wizard_state["completed_steps"].append(2)

        # Create enhanced cluster visualization with paper details
        cluster_text = f"### ✅ Clustering Complete\n\n**{len(clusters)} topic clusters identified:**\n\n"

        # Create paper lookup dict for quick access (use scored_papers for P0-3 fix)
        paper_dict = {p.paper_id: p for p in scored_papers}

        for i, cluster in enumerate(clusters, 1):
            cluster_text += f"---\n\n"
            cluster_text += f"#### 📁 Cluster {i}: {cluster.label}\n"
            cluster_text += f"**{len(cluster.paper_ids)} papers** in this topic\n\n"

            # Get papers in this cluster
            cluster_papers = [
                paper_dict[pid] for pid in cluster.paper_ids if pid in paper_dict
            ]

            # Show top 5 papers from this cluster
            display_limit = min(5, len(cluster_papers))
            cluster_text += f"**Top {display_limit} papers:**\n\n"

            for j, paper in enumerate(cluster_papers[:display_limit], 1):
                cluster_text += f"{j}. **{paper.title[:80]}{'...' if len(paper.title) > 80 else ''}**\n"
                cluster_text += f"   - Year: {paper.year or 'N/A'} | "
                cluster_text += (
                    f"Citations: {paper.citations or 0} | Source: {paper.source}\n"
                )
                if paper.abstract:
                    cluster_text += (
                        f"   - *{paper.abstract[:150]}{'...' if len(paper.abstract) > 150 else ''}*\n"
                    )
                cluster_text += "\n"

            if len(cluster_papers) > display_limit:
                cluster_text += f"   *...and {len(cluster_papers) - display_limit} more papers in this cluster*\n\n"

        # P2-1 fix: Generate clarifying questions after clustering
        # This makes Step 3 useful without waiting for report generation
        questions = generate_clarifying_questions(scored_papers, clusters, query)
        wizard_state["clarifying_questions"] = questions
        logger.info(f"Generated {len(questions)} clarifying questions after clustering")

        gr.Info(f"✅ Found {len(clusters)} topic clusters!")

        return (cluster_text, gr.update(visible=True))

    except Exception as e:
        logger.exception(f"Clustering failed: {e}")
        gr.Warning(f"⚠️ Clustering failed: {str(e)}")
        return (f"### ❌ Error\n\n{str(e)}", gr.update(visible=False))


async def generate_report_wizard() -> Tuple[str, str, str, Dict]:
    """Generate synthesis report and update wizard state."""
    try:
        scored_papers = wizard_state.get("scored_papers", [])
        clusters = wizard_state.get("clusters", [])
        query = wizard_state.get("query", "")

        if not scored_papers:
            gr.Warning(
                "⚠️ No papers to analyze. Please complete Step 2 (ranking) first."
            )
            return (
                "### ⚠️ No papers available",
                "",
                "",
                gr.update(visible=False),
            )

        # Generate synthesis
        synthesis_md = generate_synthesis(scored_papers, clusters, query)

        # Find gaps
        gaps_md = find_research_gaps(scored_papers, query)

        # Generate clarifying questions for Step 3
        questions = generate_clarifying_questions(scored_papers, clusters, query)

        # Update state
        wizard_state["synthesis"] = synthesis_md
        wizard_state["gaps"] = gaps_md
        wizard_state["clarifying_questions"] = questions

        if 4 not in wizard_state["completed_steps"]:
            wizard_state["completed_steps"].append(4)

        # Save to run history
        save_run_to_history()

        gr.Info("✅ Report generated successfully!")

        return (
            "### ✅ Report Generated\n\nYour research synthesis is ready. You can now export to Markdown, CSV, or PDF.",
            synthesis_md,
            gaps_md,
            gr.update(visible=True),
        )

    except Exception as e:
        logger.exception(f"Report generation failed: {e}")
        gr.Warning(f"⚠️ Report generation failed: {str(e)}")
        return (
            f"### ❌ Error\n\n{str(e)}",
            "",
            "",
            gr.update(visible=False),
        )


def show_clarifying_questions_wizard() -> Tuple:
    """
    Display clarifying questions for refinement with interactive UI.

    Bug 3 fix: Returns updates for Radio components to enable interactive answers.

    Returns:
        Tuple of (status_md, questions_ui_visible, q1-q5 radio updates)
    """
    questions = wizard_state.get("clarifying_questions", [])

    # Default: all radios hidden
    radio_updates = [gr.update(visible=False, choices=[], label="", value=None)] * 5

    if not questions:
        # P2-1 fix: Updated message - questions should be available after clustering
        status_text = (
            "### ℹ️ No Refinement Suggestions\n\n"
            "No clarifying questions were generated for this search. "
            "This can happen when:\n"
            "- The search results are already well-focused\n"
            "- There's limited variety in topics or time periods\n\n"
            "You can proceed to the report using the 'Skip to Report' button."
        )
        return (status_text, gr.update(visible=True), *radio_updates)

    # Build status text
    status_text = (
        f"### ❓ {len(questions)} Clarifying Questions\n\n"
        "Answer these questions below to filter your results:"
    )

    # Update radio buttons for each question
    for i, q in enumerate(questions[:5]):
        radio_updates[i] = gr.update(
            visible=True,
            choices=q["options"],
            label=q["question"],
            value=None,  # No default selection
        )

    if 3 not in wizard_state["completed_steps"]:
        wizard_state["completed_steps"].append(3)

    return (status_text, gr.update(visible=True), *radio_updates)


def apply_refinements_wizard(
    q1_answer: Optional[str],
    q2_answer: Optional[str],
    q3_answer: Optional[str],
    q4_answer: Optional[str],
    q5_answer: Optional[str],
) -> str:
    """
    Apply user's refinement answers to filter the scored papers.

    Bug 3 fix: Process answers and filter papers based on user preferences.

    Args:
        q1_answer to q5_answer: User's selected answers (or None if not answered)

    Returns:
        str: Status message describing applied refinements
    """
    questions = wizard_state.get("clarifying_questions", [])
    scored_papers = wizard_state.get("scored_papers", [])

    if not scored_papers:
        return "### ⚠️ No papers to refine. Please complete ranking first."

    # Collect answers into dict
    answers = {}
    answer_values = [q1_answer, q2_answer, q3_answer, q4_answer, q5_answer]

    for i, q in enumerate(questions[:5]):
        if i < len(answer_values) and answer_values[i] is not None:
            answers[q["key"]] = answer_values[i]

    if not answers:
        return (
            "### ℹ️ No selections made\n\n"
            "Select answers to the questions above, then click 'Apply Refinements'.\n\n"
            "Or click 'Skip to Report' to proceed without filtering."
        )

    # Use refine_query to process answers
    original_query = wizard_state.get("query", "")
    refined = refine_query(original_query, answers)

    # Apply filters to scored_papers
    filtered_papers = scored_papers.copy()
    applied_filters = []

    # Filter by year range if specified
    if "year_min" in refined or "year_max" in refined:
        year_min = refined.get("year_min")
        year_max = refined.get("year_max")
        filtered_papers = [
            p for p in filtered_papers
            if p.year is not None
            and (year_min is None or p.year >= year_min)
            and (year_max is None or p.year <= year_max)
        ]
        applied_filters.append(f"Year range: {year_min or '∞'}-{year_max or '∞'}")

    # Filter by citation threshold if specified
    if "min_citations" in refined:
        min_citations = refined["min_citations"]
        filtered_papers = [
            p for p in filtered_papers
            if (p.citations or 0) >= min_citations
        ]
        applied_filters.append(f"Min citations: {min_citations}")

    # Filter by source if specified
    if "sources" in refined:
        allowed_sources = refined["sources"]
        filtered_papers = [
            p for p in filtered_papers
            if p.source in allowed_sources
        ]
        applied_filters.append(f"Sources: {', '.join(allowed_sources)}")

    # Filter by topic if specified (check if paper is in that cluster)
    if "topic_filter" in refined:
        topic = refined["topic_filter"]
        clusters = wizard_state.get("clusters", [])
        # Find cluster with matching label
        matching_cluster = next(
            (c for c in clusters if c.label.lower() == topic.lower()), None
        )
        if matching_cluster:
            cluster_paper_ids = set(matching_cluster.paper_ids)
            filtered_papers = [
                p for p in filtered_papers
                if p.paper_id in cluster_paper_ids
            ]
            applied_filters.append(f"Topic: {topic}")

    # Check if we have enough papers after filtering
    if len(filtered_papers) < 2:
        return (
            f"### ⚠️ Too few papers after filtering\n\n"
            f"Only {len(filtered_papers)} paper(s) remain after applying:\n"
            f"{chr(10).join('- ' + f for f in applied_filters)}\n\n"
            "Try selecting different options or 'Skip to Report' to use all papers."
        )

    # Update wizard state with filtered papers
    original_count = len(scored_papers)
    wizard_state["scored_papers"] = filtered_papers
    wizard_state["refined_query"] = refined.get("query", original_query)

    logger.info(
        f"Applied refinements: {len(filtered_papers)}/{original_count} papers remain"
    )

    gr.Info(f"✅ Refinements applied! {len(filtered_papers)} papers selected.")

    return (
        f"### ✅ Refinements Applied\n\n"
        f"**Filters:**\n{chr(10).join('- ' + f for f in applied_filters)}\n\n"
        f"**Result:** {len(filtered_papers)} of {original_count} papers selected.\n\n"
        "Click 'Next' to proceed to report generation with filtered papers."
    )


def go_to_step(step: int) -> Tuple:
    """Navigate to a specific step."""
    wizard_state["current_step"] = step
    return (
        gr.update(visible=(step == 1)),  # step1_column
        gr.update(visible=(step == 2)),  # step2_column
        gr.update(visible=(step == 3)),  # step3_column
        gr.update(visible=(step == 4)),  # step4_column
        gr.update(value=update_progress_indicator()),  # progress_indicator
        gr.update(visible=(step > 1)),  # back_button
        gr.update(visible=(step < 4 and validate_step(step))),  # next_button
        gr.update(visible=True),  # cancel_button
    )


def reset_wizard() -> Tuple:
    """Reset wizard to initial state."""
    wizard_state.update(
        {
            "current_step": 1,
            "completed_steps": [],
            "can_proceed": False,
            "papers": [],
            "scored_papers": [],
            "clusters": [],
            "synthesis": "",
            "gaps": "",
            "clarifying_questions": [],
            "query": "",
        }
    )

    # P2-14 fix: Clear vector store on reset to prevent index bloat
    try:
        vector_store = get_vector_store()
        vector_store.clear()
        logger.info("Vector store cleared on wizard reset")
    except Exception as e:
        logger.warning(f"Failed to clear vector store on reset: {e}")

    return go_to_step(1)


# Create Gradio Interface
with gr.Blocks(title="Research Agent - Wizard", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔬 Research Agent")
    gr.Markdown("Discover, rank, cluster, and synthesize research papers")

    # Progress Indicator
    progress_indicator = gr.Markdown(value=update_progress_indicator())

    # Run History Viewer
    with gr.Accordion("📜 Run History", open=False):
        gr.Markdown(
            "*View your previous research runs. History is saved after completing Step 4.*"
        )
        view_history_btn = gr.Button("🔄 Refresh History", size="sm")
        history_display = gr.Markdown(value=display_run_history())

        gr.Markdown("---")
        gr.Markdown("### 🔀 Compare Two Runs")
        gr.Markdown("*Select two runs to compare their synthesis reports side-by-side.*")

        with gr.Row():
            diff_run1 = gr.Dropdown(
                label="First Run",
                choices=get_run_choices(),
                value=None,
                scale=1,
            )
            diff_run2 = gr.Dropdown(
                label="Second Run",
                choices=get_run_choices(),
                value=None,
                scale=1,
            )
            compare_runs_btn = gr.Button("📊 Compare", variant="primary", size="sm")

        diff_display = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=1):
                report1_display = gr.Markdown()
            with gr.Column(scale=1):
                report2_display = gr.Markdown()

    # Settings Panel
    with gr.Accordion("⚙️ Settings", open=False):
        gr.Markdown(
            "*Configure application defaults. Some settings require app restart to take effect.*"
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("#### 🧠 Model Settings")
                settings_embeddings_model = gr.Dropdown(
                    label="Embeddings Model",
                    choices=[
                        "BAAI/bge-small-en-v1.5",
                        "BAAI/bge-base-en-v1.5",
                        "BAAI/bge-large-en-v1.5",
                        "sentence-transformers/all-MiniLM-L6-v2",
                        "sentence-transformers/all-mpnet-base-v2",
                    ],
                    value="BAAI/bge-small-en-v1.5",
                )

            with gr.Column(scale=1):
                gr.Markdown("#### 📊 Default Values")
                settings_default_top_k = gr.Slider(
                    10, 100, value=30, step=5, label="Default Top-K Papers"
                )
                settings_cluster_min = gr.Slider(
                    2, 5, value=2, step=1, label="Min Clusters (auto-k)"
                )
                settings_cluster_max = gr.Slider(
                    5, 15, value=10, step=1, label="Max Clusters (auto-k)"
                )

            with gr.Column(scale=1):
                gr.Markdown("#### 📅 Default Year Range")
                settings_year_min = gr.Number(
                    label="Default Year Min", value=2020, precision=0
                )
                settings_year_max = gr.Number(
                    label="Default Year Max", value=2024, precision=0
                )

        with gr.Row():
            load_settings_btn = gr.Button("🔄 Load Current Settings", size="sm")
            save_settings_btn = gr.Button("💾 Save Settings", variant="primary", size="sm")

        settings_status = gr.Markdown()

    gr.Markdown("---")

    # Step 1: Search
    with gr.Column(visible=True) as step1_column:
        gr.Markdown("## Step 1: Search Papers")
        gr.Markdown("Enter your research query and fetch papers from arXiv and Semantic Scholar.")

        with gr.Row():
            search_query = gr.Textbox(
                label="Research Query",
                placeholder="e.g., machine learning, neural networks, NLP",
                scale=2,
            )
            year_min = gr.Number(label="Year Min", value=2020, precision=0, scale=1)
            year_max = gr.Number(label="Year Max", value=2024, precision=0, scale=1)
            limit = gr.Number(label="Max Papers", value=50, precision=0, scale=1)

        # Search presets
        gr.Markdown("**💾 Search Presets** - Save and load your favorite search configurations")
        with gr.Row():
            search_preset_dropdown = gr.Dropdown(
                label="Load Preset",
                choices=[],
                value=None,
                scale=2,
                interactive=True,
            )
            search_preset_name = gr.Textbox(
                label="Preset Name",
                placeholder="e.g., ML 2024, NLP Survey",
                scale=1,
            )
            # P1-12 fix: Disable save button initially (no name)
            save_search_preset_btn = gr.Button(
                "💾 Save", size="sm", scale=1, interactive=False
            )

        search_preset_status = gr.Markdown(
            "ℹ️ *Load a preset or save your current search parameters*", visible=True
        )

        # Validation status (P0-6 fix)
        search_validation_status = gr.Markdown(
            "✅ **Ready to search**",
            visible=True,
        )

        search_btn = gr.Button("🔍 Search Papers", variant="primary", size="lg", interactive=True)

        # Loading state
        with gr.Column(visible=False) as search_loading:
            gr.Markdown("🔄 **Searching for papers...**\n\nThis may take 30-60 seconds.")

        # Results
        search_status = gr.Markdown()

        # P2-13 fix: Source availability status banner
        source_status_banner = gr.Markdown(
            visible=False,
            elem_classes=["warning-banner"],
        )

        with gr.Row():
            with gr.Column(scale=2):
                search_results = gr.Dataframe(
                    label="Papers Found",
                    wrap=True,
                    interactive=False,
                    column_widths=["10%", "50%", "10%", "15%", "15%"],
                )
            with gr.Column(scale=1):
                gr.Markdown("#### 📄 Paper Preview")
                gr.Markdown(
                    "*Paper details will appear here*"
                )
                search_preview_help = gr.Markdown(
                    "After searching, you can review papers before proceeding to ranking.",
                    visible=True,
                )

        # Empty state
        with gr.Column(visible=False) as search_empty:
            gr.Markdown(
                "### 🔍 No papers found\n\n**Suggestions:**\n- Use broader search terms\n- Expand year range\n- Try different keywords"
            )

    # Step 2: Rank & Cluster
    with gr.Column(visible=False) as step2_column:
        gr.Markdown("## Step 2: Rank & Cluster")
        gr.Markdown(
            "Adjust scoring weights and cluster papers by topic. The system will automatically group related papers."
        )

        gr.Markdown("### 📊 Ranking Weights")
        gr.Markdown(
            "Adjust how much each factor contributes to the paper score. Weights should sum to ~1.0."
        )

        # Ranking presets
        gr.Markdown("**Quick Presets:**")
        with gr.Row():
            preset_balanced_btn = gr.Button("⚖️ Balanced", size="sm", scale=1)
            preset_freshness_btn = gr.Button("🆕 Freshness", size="sm", scale=1)
            preset_academic_btn = gr.Button("🎓 Academic", size="sm", scale=1)
            preset_exploratory_btn = gr.Button("🔍 Exploratory", size="sm", scale=1)

        preset_status = gr.Markdown(
            "ℹ️ *Choose a preset or adjust sliders manually*", visible=True
        )

        with gr.Row():
            weight_rel = gr.Slider(
                0, 1, value=0.6, step=0.1, label="Relevance Weight (semantic match)"
            )
            weight_recency = gr.Slider(
                0, 1, value=0.2, step=0.1, label="Recency Weight (publication year)"
            )
            weight_cite = gr.Slider(
                0, 1, value=0.2, step=0.1, label="Citation Weight (impact)"
            )

        with gr.Row():
            k_papers = gr.Number(
                label="Top K Papers to Keep", value=30, precision=0, scale=1
            )
            rank_btn = gr.Button("📊 Rank Papers", variant="primary", size="lg")

        rank_status = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=2):
                rank_results = gr.Dataframe(
                    label="Ranked Papers",
                    wrap=True,
                    interactive=False,
                    column_widths=["5%", "45%", "15%", "10%", "10%", "10%", "5%"],
                )
            with gr.Column(scale=1):
                gr.Markdown("#### 📄 Paper Preview")
                gr.Markdown(
                    "*Click on a paper row in the table to see details here*"
                )
                rank_preview_title = gr.Textbox(
                    label="Title", lines=2, interactive=False, visible=False
                )
                rank_preview_abstract = gr.Textbox(
                    label="Abstract", lines=8, interactive=False, visible=False
                )
                rank_preview_scores = gr.Markdown(visible=False)
                rank_preview_link = gr.Markdown(visible=False)

        # Score Transparency Section
        with gr.Accordion("📊 Understanding Paper Scores", open=False):
            gr.Markdown("""
            ### How Papers Are Scored

            Each paper receives a **Total Score** based on three weighted components:

            **1. Relevance Score (Default: 60%)**
            - Measures semantic similarity between paper abstract and your query
            - Uses cosine similarity from BAAI/bge-small-en-v1.5 embeddings
            - Range: 0.0 (not relevant) to 1.0 (highly relevant)
            - Formula: `(cosine_similarity + 1.0) / 2.0`

            **2. Recency Score (Default: 20%)**
            - Rewards newer publications
            - Normalized linearly across years 2000-2025
            - Range: 0.0 (year 2000) to 1.0 (year 2025)
            - Papers outside this range are clamped

            **3. Citation Score (Default: 20%)**
            - Measures academic impact
            - Uses logarithmic normalization: `log(1 + citations) / log(1 + max_citations)`
            - Range: 0.0 (no citations) to 1.0 (most cited in result set)

            **Total Score Formula:**
            ```
            Total = (w_rel × Relevance) + (w_recency × Recency) + (w_cite × Citations)
            ```

            **⚠️ Weight Redistribution (Missing Citation Data):**

            When citation data is unavailable (common for arXiv papers), the citation
            weight is **redistributed proportionally** to relevance and recency:

            - Original weights: 60% / 20% / 20% (rel / recency / cite)
            - If citations unavailable: 75% / 25% / 0% (effective weights)
            - Formula: `new_rel = rel + cite × (rel / (rel + recency))`

            This ensures fair comparison between papers with and without citation data.
            Papers with redistributed weights will show higher scores because their
            effective weights exclude the zero-contribution citation component.

            **Example (with citations):**
            - Paper: 2023, 150 citations, relevance 0.85
            - Weights: 0.6 / 0.2 / 0.2
            - Total = (0.6 × 0.85) + (0.2 × 0.92) + (0.2 × 0.65) = **0.824**

            **Example (without citations - weights redistributed):**
            - Paper: 2023, no citations, relevance 0.85
            - Original weights: 0.6 / 0.2 / 0.2 → Effective: 0.75 / 0.25 / 0.0
            - Total = (0.75 × 0.85) + (0.25 × 0.92) + (0.0 × 0.0) = **0.868**

            **Adjust the weights above to prioritize different factors!**
            """)

        gr.Markdown("### 🎯 Topic Clustering")
        gr.Markdown(
            "Group papers by topic. Set to 0 for automatic cluster detection."
        )

        with gr.Row():
            n_clusters = gr.Number(
                label="Number of Clusters (0 = auto)", value=0, precision=0, scale=1
            )
            cluster_btn = gr.Button("🎯 Cluster Papers", variant="primary", size="lg")

        cluster_results = gr.Markdown()

    # Step 3: Review & Refine
    with gr.Column(visible=False) as step3_column:
        gr.Markdown("## Step 3: Review & Refine (Optional)")
        gr.Markdown(
            "Answer these questions to filter your results, or skip to generate your report."
        )

        show_questions_btn = gr.Button(
            "❓ Load Clarifying Questions", variant="secondary", size="lg"
        )
        questions_display = gr.Markdown()

        # Bug 3 fix: Add interactive question UI (up to 5 questions)
        # These will be shown/hidden dynamically based on available questions
        with gr.Column(visible=False) as questions_ui_column:
            q1_radio = gr.Radio(choices=[], label="Question 1", visible=False)
            q2_radio = gr.Radio(choices=[], label="Question 2", visible=False)
            q3_radio = gr.Radio(choices=[], label="Question 3", visible=False)
            q4_radio = gr.Radio(choices=[], label="Question 4", visible=False)
            q5_radio = gr.Radio(choices=[], label="Question 5", visible=False)

            with gr.Row():
                apply_refinements_btn = gr.Button(
                    "✨ Apply Refinements", variant="primary", size="lg"
                )
                skip_refinements_btn = gr.Button(
                    "⏭️ Skip to Report", variant="secondary", size="lg"
                )

            refinement_status = gr.Markdown()

    # Step 4: Report & Export
    with gr.Column(visible=False) as step4_column:
        gr.Markdown("## Step 4: Report & Export")
        gr.Markdown(
            "Generate your research synthesis and export the results in your preferred format."
        )

        report_btn = gr.Button(
            "📄 Generate Report", variant="primary", size="lg"
        )

        report_status = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("#### 📝 Synthesis")
                synthesis_output = gr.Markdown()
            with gr.Column(scale=1):
                gr.Markdown("#### 🔍 Research Gaps")
                gaps_output = gr.Markdown()

        gr.Markdown("### 📥 Export Options")
        gr.Markdown(
            "Download your research report in Markdown, CSV, or PDF format."
        )

        with gr.Row():
            export_md_btn = gr.Button("📄 Download Markdown", size="lg")
            export_csv_btn = gr.Button("📊 Download CSV", size="lg")
            export_pdf_btn = gr.Button("📕 Download PDF", size="lg")

        download_file = gr.File(label="Download", visible=False)

    # Navigation Buttons
    gr.Markdown("---")
    with gr.Row():
        cancel_button = gr.Button("❌ Cancel & Reset", size="sm")
        back_button = gr.Button("← Back", visible=False, size="sm")
        next_button = gr.Button("Next →", visible=False, variant="primary", size="sm")

    # Wire up Step 1: Search input validation (P0-6 fix)
    for input_component in [search_query, year_min, year_max]:
        input_component.change(
            fn=validate_search_inputs,
            inputs=[search_query, year_min, year_max],
            outputs=[search_btn, search_validation_status],
        )

    # Wire up Step 1: Search (P2-13 fix: include source status banner)
    search_btn.click(
        fn=lambda: gr.update(visible=True),
        outputs=[search_loading],
    ).then(
        fn=search_papers_wizard,
        inputs=[search_query, year_min, year_max, limit],
        outputs=[
            search_status,
            search_results,
            search_loading,
            search_empty,
            next_button,
            source_status_banner,
        ],
    ).then(
        # P2-13 fix: Show/hide banner based on content
        fn=lambda status: gr.update(visible=bool(status)),
        inputs=[source_status_banner],
        outputs=[source_status_banner],
    ).then(
        fn=lambda: update_progress_indicator(),
        outputs=[progress_indicator],
    )

    # Wire up Step 1: Search Presets (P1-12 fix: include weights)
    save_search_preset_btn.click(
        fn=save_search_preset,
        inputs=[
            search_preset_name,
            search_query,
            year_min,
            year_max,
            limit,
            weight_rel,
            weight_recency,
            weight_cite,
        ],
        outputs=[search_preset_dropdown, search_preset_status],
    )

    search_preset_dropdown.change(
        fn=load_search_preset,
        inputs=[search_preset_dropdown],
        outputs=[
            search_query,
            year_min,
            year_max,
            limit,
            weight_rel,
            weight_recency,
            weight_cite,
            search_preset_status,
        ],
    )

    # P1-12 fix: Enable/disable save button based on preset name
    search_preset_name.change(
        fn=lambda name: gr.update(interactive=bool(name and name.strip())),
        inputs=[search_preset_name],
        outputs=[save_search_preset_btn],
    )

    # Wire up Run History
    view_history_btn.click(
        fn=display_run_history,
        outputs=[history_display],
    ).then(
        fn=get_run_choices,
        outputs=[diff_run1],
    ).then(
        fn=get_run_choices,
        outputs=[diff_run2],
    )

    # Wire up Report Diff Comparison
    compare_runs_btn.click(
        fn=compare_runs,
        inputs=[diff_run1, diff_run2],
        outputs=[diff_display, report1_display, report2_display],
    )

    # Wire up Settings
    save_settings_btn.click(
        fn=save_settings,
        inputs=[
            settings_embeddings_model,
            settings_default_top_k,
            settings_cluster_min,
            settings_cluster_max,
            settings_year_min,
            settings_year_max,
        ],
        outputs=[settings_status],
    )

    load_settings_btn.click(
        fn=load_current_settings,
        outputs=[
            settings_embeddings_model,
            settings_default_top_k,
            settings_cluster_min,
            settings_cluster_max,
            settings_year_min,
            settings_year_max,
        ],
    )

    # Wire up Step 2: Ranking Presets
    preset_balanced_btn.click(
        fn=lambda: apply_ranking_preset("Balanced"),
        outputs=[weight_rel, weight_recency, weight_cite, preset_status],
    )

    preset_freshness_btn.click(
        fn=lambda: apply_ranking_preset("Freshness"),
        outputs=[weight_rel, weight_recency, weight_cite, preset_status],
    )

    preset_academic_btn.click(
        fn=lambda: apply_ranking_preset("Academic"),
        outputs=[weight_rel, weight_recency, weight_cite, preset_status],
    )

    preset_exploratory_btn.click(
        fn=lambda: apply_ranking_preset("Exploratory"),
        outputs=[weight_rel, weight_recency, weight_cite, preset_status],
    )

    # Wire up Step 2: Ranking
    rank_btn.click(
        fn=rank_papers_wizard,
        inputs=[weight_rel, weight_recency, weight_cite, k_papers],
        outputs=[rank_status, rank_results, cluster_btn],
    ).then(
        fn=lambda: update_progress_indicator(),
        outputs=[progress_indicator],
    )

    # Wire up Step 2: Preview panel (P1-9 fix)
    rank_results.select(
        fn=show_paper_preview,
        outputs=[
            rank_preview_title,
            rank_preview_abstract,
            rank_preview_scores,
            rank_preview_link,
        ],
    )

    # Wire up Step 2: Clustering
    cluster_btn.click(
        fn=cluster_papers_wizard,
        inputs=[n_clusters],
        outputs=[cluster_results, next_button],
    ).then(
        fn=lambda: update_progress_indicator(),
        outputs=[progress_indicator],
    )

    # Wire up Step 3: Questions (Bug 3 fix: interactive UI)
    show_questions_btn.click(
        fn=show_clarifying_questions_wizard,
        outputs=[
            questions_display,
            questions_ui_column,
            q1_radio,
            q2_radio,
            q3_radio,
            q4_radio,
            q5_radio,
        ],
    ).then(
        fn=lambda: update_progress_indicator(),
        outputs=[progress_indicator],
    )

    # Wire up Step 3: Apply Refinements (Bug 3 fix)
    apply_refinements_btn.click(
        fn=apply_refinements_wizard,
        inputs=[q1_radio, q2_radio, q3_radio, q4_radio, q5_radio],
        outputs=[refinement_status],
    )

    # Wire up Step 3: Skip to Report (navigates to Step 4)
    skip_refinements_btn.click(
        fn=lambda: go_to_step(4),
        outputs=[
            step1_column,
            step2_column,
            step3_column,
            step4_column,
            progress_indicator,
            back_button,
            next_button,
            cancel_button,
        ],
    )

    # Wire up Step 4: Report Generation
    report_btn.click(
        fn=generate_report_wizard,
        outputs=[report_status, synthesis_output, gaps_output, download_file],
    ).then(
        fn=lambda: update_progress_indicator(),
        outputs=[progress_indicator],
    )

    # Wire up Step 4: Export buttons (P1-11 fix: include search/ranking params)
    export_md_btn.click(
        fn=lambda: export_synthesis_to_markdown(
            wizard_state["scored_papers"],
            wizard_state["clusters"],
            wizard_state["query"],
            wizard_state["synthesis"],
            wizard_state["gaps"],
            "research_report.md",
            year_min=wizard_state.get("year_min"),
            year_max=wizard_state.get("year_max"),
            weight_rel=wizard_state.get("weight_rel"),
            weight_recency=wizard_state.get("weight_recency"),
            weight_cite=wizard_state.get("weight_cite"),
        ),
        outputs=[download_file],
    )

    export_csv_btn.click(
        fn=lambda: export_scored_papers_to_csv(
            wizard_state["scored_papers"],
            "research_papers.csv",
            query=wizard_state.get("query"),
            year_min=wizard_state.get("year_min"),
            year_max=wizard_state.get("year_max"),
            weight_rel=wizard_state.get("weight_rel"),
            weight_recency=wizard_state.get("weight_recency"),
            weight_cite=wizard_state.get("weight_cite"),
        ),
        outputs=[download_file],
    )

    export_pdf_btn.click(
        fn=lambda: export_synthesis_to_pdf(
            wizard_state["scored_papers"],
            wizard_state["clusters"],
            wizard_state["query"],
            wizard_state["synthesis"],
            wizard_state["gaps"],
            "research_report.pdf",
            year_min=wizard_state.get("year_min"),
            year_max=wizard_state.get("year_max"),
            weight_rel=wizard_state.get("weight_rel"),
            weight_recency=wizard_state.get("weight_recency"),
            weight_cite=wizard_state.get("weight_cite"),
        ),
        outputs=[download_file],
    )

    # Wire up navigation
    next_button.click(
        fn=lambda: go_to_step(wizard_state["current_step"] + 1),
        outputs=[
            step1_column,
            step2_column,
            step3_column,
            step4_column,
            progress_indicator,
            back_button,
            next_button,
            cancel_button,
        ],
    )

    back_button.click(
        fn=lambda: go_to_step(wizard_state["current_step"] - 1),
        outputs=[
            step1_column,
            step2_column,
            step3_column,
            step4_column,
            progress_indicator,
            back_button,
            next_button,
            cancel_button,
        ],
    )

    cancel_button.click(
        fn=reset_wizard,
        outputs=[
            step1_column,
            step2_column,
            step3_column,
            step4_column,
            progress_indicator,
            back_button,
            next_button,
            cancel_button,
        ],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
