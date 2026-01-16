"""Step 2: Ranking functionality for Gradio UI."""

import logging
from typing import Dict, Tuple

import gradio as gr
import pandas as pd

from ...features.ranking import get_scorer
from .base import wizard_state

logger = logging.getLogger(__name__)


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

        gr.Info(f"✅ Scored all {len(scored_papers)} papers → Selected Top {k} for analysis")

        return (
            f"### ✅ Ranked Papers\n\n"
            f"Scored {len(scored_papers)} papers, **selected Top {k}** for clustering & report.\n\n"
            f"Weights: Relevance {weight_rel:.0%}, Recency {weight_recency:.0%}, "
            f"Citations {weight_cite:.0%}",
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
