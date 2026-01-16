"""Settings management for Gradio UI."""

import logging
from typing import Tuple

import gradio as gr

from .base import wizard_state

logger = logging.getLogger(__name__)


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
