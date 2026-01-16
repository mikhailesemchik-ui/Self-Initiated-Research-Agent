"""Gradio UI feature modules.

This package contains the modular components for the Gradio wizard interface.
"""

from .base import (
    RANKING_PRESETS,
    get_source_status_message,
    get_step_status,
    get_wizard_state,
    reset_wizard_state,
    update_progress_indicator,
    update_wizard_state,
    validate_step,
    wizard_state,
)
from .clustering_step import cluster_papers_wizard
from .presets import (
    apply_ranking_preset,
    compare_runs,
    display_run_history,
    get_run_choices,
    load_search_preset,
    save_run_to_history,
    save_search_preset,
)
from .ranking_step import rank_papers_wizard
from .report_step import generate_report_wizard
from .review_step import (
    apply_refinements_wizard,
    go_to_step,
    reset_wizard,
    show_clarifying_questions_wizard,
)
from .search_step import search_papers_wizard
from .settings import load_current_settings, save_settings
from .validation import show_paper_preview, validate_search_inputs

__all__ = [
    # Base
    "wizard_state",
    "RANKING_PRESETS",
    "get_wizard_state",
    "update_wizard_state",
    "reset_wizard_state",
    "get_step_status",
    "update_progress_indicator",
    "validate_step",
    "get_source_status_message",
    # Presets
    "apply_ranking_preset",
    "save_search_preset",
    "load_search_preset",
    "save_run_to_history",
    "display_run_history",
    "get_run_choices",
    "compare_runs",
    # Settings
    "save_settings",
    "load_current_settings",
    # Validation
    "validate_search_inputs",
    "show_paper_preview",
    # Step functions
    "search_papers_wizard",
    "rank_papers_wizard",
    "cluster_papers_wizard",
    "show_clarifying_questions_wizard",
    "apply_refinements_wizard",
    "generate_report_wizard",
    # Navigation
    "go_to_step",
    "reset_wizard",
]
