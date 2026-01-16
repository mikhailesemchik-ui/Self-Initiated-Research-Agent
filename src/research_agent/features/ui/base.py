"""Base module for Gradio UI - shared state and constants.

This module contains the wizard state and constants shared across all UI modules.
"""

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Wizard state - central state management for the wizard flow
wizard_state: Dict[str, Any] = {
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
RANKING_PRESETS: Dict[str, Dict[str, Any]] = {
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


def get_wizard_state() -> Dict[str, Any]:
    """Get the current wizard state."""
    return wizard_state


def update_wizard_state(key: str, value: Any) -> None:
    """Update a value in the wizard state."""
    wizard_state[key] = value


def reset_wizard_state() -> None:
    """Reset the wizard state to initial values."""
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
            "source_status": {
                "arxiv": {"available": True, "last_check": None, "error": None},
                "openalex": {"available": True, "last_check": None, "error": None},
                "s2": {"available": True, "last_check": None, "error": None},
            },
        }
    )
    logger.info("Wizard state reset")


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


def get_source_status_message() -> str:
    """
    Generate a status message about source availability.

    P2-13 fix: Show banner when sources are unavailable.

    Returns:
        str: Status message markdown, empty if all sources available
    """
    status = wizard_state["source_status"]
    messages: List[str] = []

    if not status["arxiv"]["available"]:
        check_time = status["arxiv"]["last_check"] or "unknown"
        messages.append(f"⚠️ arXiv unavailable (last check: {check_time})")

    # OpenAlex is primary source for citations
    openalex_available = status["openalex"]["available"]
    s2_available = status["s2"]["available"]

    if not openalex_available and not s2_available:
        messages.append(
            "⚠️ **Citation sources unavailable**: Both OpenAlex and Semantic Scholar failed.\n\n"
            "   → Citation data will not be available for this search.\n"
            "   → Results are from arXiv only."
        )
    elif not openalex_available and s2_available:
        messages.append(
            "ℹ️ **Using Semantic Scholar fallback**: OpenAlex was unavailable.\n"
            "   → Citation data is from Semantic Scholar."
        )

    if messages:
        return "\n\n".join(messages)
    return ""
