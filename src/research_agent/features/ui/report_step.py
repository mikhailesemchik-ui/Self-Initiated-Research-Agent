"""Step 4: Report generation functionality for Gradio UI."""

import logging
from typing import Dict, Tuple

import gradio as gr

from ...features.agent import generate_clarifying_questions
from ...features.synthesis import find_research_gaps, generate_synthesis
from .base import wizard_state
from .presets import save_run_to_history

logger = logging.getLogger(__name__)


async def generate_report_wizard() -> Tuple[str, str, str, Dict]:
    """Generate synthesis report and update wizard state."""
    try:
        scored_papers = wizard_state.get("scored_papers", [])
        clusters = wizard_state.get("clusters", [])
        query = wizard_state.get("query", "")

        if not scored_papers:
            gr.Warning("⚠️ No papers to analyze. Please complete Step 2 (ranking) first.")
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
            "### ✅ Report Generated\n\n"
            "Your research synthesis is ready. You can now export to Markdown, CSV, or PDF.",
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
