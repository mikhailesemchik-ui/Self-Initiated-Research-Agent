"""Step 2: Clustering functionality for Gradio UI."""

import logging
from typing import Dict, Tuple

import gradio as gr

from ...features.agent import generate_clarifying_questions
from ...features.clustering import get_clusterer
from .base import wizard_state

logger = logging.getLogger(__name__)


async def cluster_papers_wizard(n_clusters: int) -> Tuple[str, Dict]:
    """Cluster papers and update wizard state."""
    try:
        # P0-3 fix: Use scored_papers (TopK subset) instead of all papers
        scored_papers = wizard_state.get("scored_papers", [])
        query = wizard_state.get("query", "")

        if not scored_papers:
            gr.Warning("⚠️ No ranked papers to cluster. Please rank papers first.")
            return (
                "### ⚠️ No ranked papers available\n\n"
                "Please click 'Rank Papers' first to score and select top papers.",
                gr.update(visible=False),
            )

        if len(scored_papers) < 3:
            gr.Warning("ℹ️ Not enough papers to cluster (minimum 3 required).")
            return (
                f"### ℹ️ Not enough papers\n\n"
                f"Clustering requires at least 3 papers. You have {len(scored_papers)}.",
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

        # Create enhanced cluster visualization
        cluster_text = (
            f"### ✅ Clustering Complete\n\n**{len(clusters)} topic clusters identified:**\n\n"
        )

        paper_dict = {p.paper_id: p for p in scored_papers}

        for i, cluster in enumerate(clusters, 1):
            cluster_text += "---\n\n"
            cluster_text += f"#### 📁 Cluster {i}: {cluster.label}\n"
            cluster_text += f"**{len(cluster.paper_ids)} papers** in this topic\n\n"

            cluster_papers = [paper_dict[pid] for pid in cluster.paper_ids if pid in paper_dict]

            display_limit = min(5, len(cluster_papers))
            cluster_text += f"**Top {display_limit} papers:**\n\n"

            for j, paper in enumerate(cluster_papers[:display_limit], 1):
                cluster_text += (
                    f"{j}. **{paper.title[:80]}{'...' if len(paper.title) > 80 else ''}**\n"
                )
                cluster_text += f"   - Year: {paper.year or 'N/A'} | "
                cluster_text += f"Citations: {paper.citations or 0} | Source: {paper.source}\n"
                if paper.abstract:
                    abstract_preview = paper.abstract[:150]
                    cluster_text += (
                        f"   - *{abstract_preview}{'...' if len(paper.abstract) > 150 else ''}*\n"
                    )
                cluster_text += "\n"

            if len(cluster_papers) > display_limit:
                cluster_text += (
                    f"   *...and {len(cluster_papers) - display_limit} more papers in this cluster*"
                    "\n\n"
                )

        # P2-1 fix: Generate clarifying questions after clustering
        questions = generate_clarifying_questions(scored_papers, clusters, query)
        wizard_state["clarifying_questions"] = questions
        logger.info(f"Generated {len(questions)} clarifying questions after clustering")

        gr.Info(f"✅ Found {len(clusters)} topic clusters!")

        return (cluster_text, gr.update(visible=True))

    except Exception as e:
        logger.exception(f"Clustering failed: {e}")
        gr.Warning(f"⚠️ Clustering failed: {str(e)}")
        return (f"### ❌ Error\n\n{str(e)}", gr.update(visible=False))
