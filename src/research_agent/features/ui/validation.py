"""Input validation for Gradio UI."""

import logging
from typing import Dict, Tuple

import gradio as gr

from .base import wizard_state

logger = logging.getLogger(__name__)


def validate_search_inputs(query: str, year_min: int, year_max: int) -> Tuple[Dict, str]:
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


def show_paper_preview(evt: gr.SelectData) -> Tuple[Dict, Dict, Dict, Dict]:
    """
    Show paper preview when a row is selected in the results table.

    P1-9 fix: Wire up preview panel to show paper details on row click.

    Args:
        evt: Gradio SelectData event containing row index

    Returns:
        Tuple of (title_update, abstract_update, scores_update, link_update)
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
