"""Step 3: Review and refinement functionality for Gradio UI."""

import logging
from typing import Optional, Tuple

import gradio as gr

from ...features.agent import refine_query
from .base import update_progress_indicator, validate_step, wizard_state

logger = logging.getLogger(__name__)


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
            value=None,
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
            p
            for p in filtered_papers
            if p.year is not None
            and (year_min is None or p.year >= year_min)
            and (year_max is None or p.year <= year_max)
        ]
        applied_filters.append(f"Year range: {year_min or '∞'}-{year_max or '∞'}")

    # Filter by citation threshold if specified
    if "min_citations" in refined:
        min_citations = refined["min_citations"]
        filtered_papers = [p for p in filtered_papers if (p.citations or 0) >= min_citations]
        applied_filters.append(f"Min citations: {min_citations}")

    # Filter by source if specified
    if "sources" in refined:
        allowed_sources = refined["sources"]
        filtered_papers = [p for p in filtered_papers if p.source in allowed_sources]
        applied_filters.append(f"Sources: {', '.join(allowed_sources)}")

    # Filter by topic if specified
    if "topic_filter" in refined:
        topic = refined["topic_filter"]
        clusters = wizard_state.get("clusters", [])
        matching_cluster = next((c for c in clusters if c.label.lower() == topic.lower()), None)
        if matching_cluster:
            cluster_paper_ids = set(matching_cluster.paper_ids)
            filtered_papers = [p for p in filtered_papers if p.paper_id in cluster_paper_ids]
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

    logger.info(f"Applied refinements: {len(filtered_papers)}/{original_count} papers remain")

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
    from ...embeddings import get_vector_store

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
