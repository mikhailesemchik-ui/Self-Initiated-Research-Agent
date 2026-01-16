"""Preset and history management for Gradio UI."""

import difflib
import logging
from datetime import datetime
from typing import Dict, List, Tuple

import gradio as gr

from .base import RANKING_PRESETS, wizard_state

logger = logging.getLogger(__name__)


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
        return ("", 2020, 2024, 50, 0.6, 0.2, 0.2, "")

    preset = wizard_state["saved_searches"][preset_name]

    gr.Info(f"✅ Loaded preset: {preset_name}")

    return (
        preset["query"],
        preset["year_min"],
        preset["year_max"],
        preset["limit"],
        preset.get("weight_rel", 0.6),
        preset.get("weight_recency", 0.2),
        preset.get("weight_cite", 0.2),
        f"✅ Loaded **{preset_name}**",
    )


def save_run_to_history() -> None:
    """Save current research run to history."""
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

    wizard_state["run_history"].insert(0, run_entry)

    # Keep only last 10 runs
    if len(wizard_state["run_history"]) > 10:
        wizard_state["run_history"] = wizard_state["run_history"][:10]


def display_run_history() -> str:
    """Display run history as formatted markdown."""
    history = wizard_state.get("run_history", [])

    if not history:
        return (
            "### 📜 No Run History\n\n"
            "Complete a research run (through Step 4) to see your history here."
        )

    history_text = f"### 📜 Run History\n\n**{len(history)} recent research runs:**\n\n"

    for i, run in enumerate(history, 1):
        history_text += "---\n\n"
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

    return [f"Run {i}: {run['query']} ({run['timestamp']})" for i, run in enumerate(history, 1)]


def compare_runs(run1_index: str, run2_index: str) -> Tuple[str, str, str]:
    """Compare two research runs side-by-side."""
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
        report1 = f"""### Run {idx1 + 1}: {run1["query"]}
**{run1["timestamp"]}**

**Papers:** {run1["papers_found"]} found, {run1["papers_ranked"]} ranked
**Clusters:** {run1["clusters_found"]}

**Synthesis Preview:**
{run1.get("synthesis_preview", "N/A")}
"""

        report2 = f"""### Run {idx2 + 1}: {run2["query"]}
**{run2["timestamp"]}**

**Papers:** {run2["papers_found"]} found, {run2["papers_ranked"]} ranked
**Clusters:** {run2["clusters_found"]}

**Synthesis Preview:**
{run2.get("synthesis_preview", "N/A")}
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
