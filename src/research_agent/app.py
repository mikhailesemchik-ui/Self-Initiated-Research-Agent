"""Gradio UI for Research Agent - Wizard Flow.

This is the main application that combines all features into a user-friendly wizard interface.
The business logic has been modularized into features/ui/ subdirectory.
"""

import logging

import gradio as gr

from .features.export.csv_exporter import export_scored_papers_to_csv
from .features.export.markdown_exporter import export_synthesis_to_markdown
from .features.export.pdf_exporter import export_synthesis_to_pdf

# Import all UI logic from feature modules
from .features.ui import (
    apply_ranking_preset,
    apply_refinements_wizard,
    cluster_papers_wizard,
    compare_runs,
    display_run_history,
    generate_report_wizard,
    get_run_choices,
    go_to_step,
    load_current_settings,
    load_search_preset,
    rank_papers_wizard,
    reset_wizard,
    save_search_preset,
    save_settings,
    search_papers_wizard,
    show_clarifying_questions_wizard,
    show_paper_preview,
    update_progress_indicator,
    validate_search_inputs,
    wizard_state,
)

logger = logging.getLogger(__name__)


# Create Gradio Interface
with gr.Blocks(title="Research Agent - Wizard", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔬 Research Agent")
    gr.Markdown("Discover, rank, cluster, and synthesize research papers")

    # Progress Indicator
    progress_indicator = gr.Markdown(value=update_progress_indicator())

    # Run History Viewer
    with gr.Accordion("📜 Run History", open=False):
        gr.Markdown("*View your previous research runs. History is saved after completing Step 4.*")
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
                settings_year_min = gr.Number(label="Default Year Min", value=2020, precision=0)
                settings_year_max = gr.Number(label="Default Year Max", value=2024, precision=0)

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
            save_search_preset_btn = gr.Button("💾 Save", size="sm", scale=1, interactive=False)

        search_preset_status = gr.Markdown(
            "ℹ️ *Load a preset or save your current search parameters*", visible=True
        )

        search_validation_status = gr.Markdown(
            "✅ **Ready to search**",
            visible=True,
        )

        search_btn = gr.Button("🔍 Search Papers", variant="primary", size="lg", interactive=True)

        with gr.Column(visible=False) as search_loading:
            gr.Markdown("🔄 **Searching for papers...**\n\nThis may take 30-60 seconds.")

        search_status = gr.Markdown()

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
                gr.Markdown("*Paper details will appear here*")
                search_preview_help = gr.Markdown(
                    "After searching, you can review papers before proceeding to ranking.",
                    visible=True,
                )

        with gr.Column(visible=False) as search_empty:
            gr.Markdown(
                "### 🔍 No papers found\n\n"
                "**Suggestions:**\n- Use broader search terms\n"
                "- Expand year range\n- Try different keywords"
            )

    # Step 2: Rank & Cluster
    with gr.Column(visible=False) as step2_column:
        gr.Markdown("## Step 2: Rank & Cluster")
        gr.Markdown(
            "Adjust scoring weights and cluster papers by topic. "
            "The system will automatically group related papers."
        )

        gr.Markdown("### 📊 Ranking Weights")
        gr.Markdown(
            "Adjust how much each factor contributes to the paper score. Weights should sum to ~1.0."
        )

        gr.Markdown("**Quick Presets:**")
        with gr.Row():
            preset_balanced_btn = gr.Button("⚖️ Balanced", size="sm", scale=1)
            preset_freshness_btn = gr.Button("🆕 Freshness", size="sm", scale=1)
            preset_academic_btn = gr.Button("🎓 Academic", size="sm", scale=1)
            preset_exploratory_btn = gr.Button("🔍 Exploratory", size="sm", scale=1)

        preset_status = gr.Markdown("ℹ️ *Choose a preset or adjust sliders manually*", visible=True)

        with gr.Row():
            weight_rel = gr.Slider(
                0, 1, value=0.6, step=0.1, label="Relevance Weight (semantic match)"
            )
            weight_recency = gr.Slider(
                0, 1, value=0.2, step=0.1, label="Recency Weight (publication year)"
            )
            weight_cite = gr.Slider(0, 1, value=0.2, step=0.1, label="Citation Weight (impact)")

        with gr.Row():
            k_papers = gr.Number(label="Top K Papers to Keep", value=30, precision=0, scale=1)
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
                gr.Markdown("*Click on a paper row in the table to see details here*")
                rank_preview_title = gr.Textbox(
                    label="Title", lines=2, interactive=False, visible=False
                )
                rank_preview_abstract = gr.Textbox(
                    label="Abstract", lines=8, interactive=False, visible=False
                )
                rank_preview_scores = gr.Markdown(visible=False)
                rank_preview_link = gr.Markdown(visible=False)

        with gr.Accordion("📊 Understanding Paper Scores", open=False):
            gr.Markdown("""
            ### How Papers Are Scored

            Each paper receives a **Total Score** based on three weighted components:

            **1. Relevance Score (Default: 60%)**
            - Measures semantic similarity between paper abstract and your query
            - Uses cosine similarity from BAAI/bge-small-en-v1.5 embeddings
            - Range: 0.0 (not relevant) to 1.0 (highly relevant)

            **2. Recency Score (Default: 20%)**
            - Rewards newer publications
            - Normalized linearly across years 2000-2025
            - Range: 0.0 (year 2000) to 1.0 (year 2025)

            **3. Citation Score (Default: 20%)**
            - Measures academic impact
            - Uses logarithmic normalization
            - Range: 0.0 (no citations) to 1.0 (most cited in result set)

            **⚠️ Weight Redistribution (Missing Citation Data):**
            When citation data is unavailable, the citation weight is redistributed
            proportionally to relevance and recency.

            **Adjust the weights above to prioritize different factors!**
            """)

        gr.Markdown("### 🎯 Topic Clustering")
        gr.Markdown("Group papers by topic. Set to 0 for automatic cluster detection.")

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
                skip_refinements_btn = gr.Button("⏭️ Skip to Report", variant="secondary", size="lg")

            refinement_status = gr.Markdown()

    # Step 4: Report & Export
    with gr.Column(visible=False) as step4_column:
        gr.Markdown("## Step 4: Report & Export")
        gr.Markdown(
            "Generate your research synthesis and export the results in your preferred format."
        )

        report_btn = gr.Button("📄 Generate Report", variant="primary", size="lg")

        report_status = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("#### 📝 Synthesis")
                synthesis_output = gr.Markdown()
            with gr.Column(scale=1):
                gr.Markdown("#### 🔍 Research Gaps")
                gaps_output = gr.Markdown()

        gr.Markdown("### 📥 Export Options")
        gr.Markdown("Download your research report in Markdown, CSV, or PDF format.")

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

    # Wire up Step 1: Search input validation
    for input_component in [search_query, year_min, year_max]:
        input_component.change(
            fn=validate_search_inputs,
            inputs=[search_query, year_min, year_max],
            outputs=[search_btn, search_validation_status],
        )

    # Wire up Step 1: Search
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
        fn=lambda status: gr.update(visible=bool(status)),
        inputs=[source_status_banner],
        outputs=[source_status_banner],
    ).then(
        fn=lambda: update_progress_indicator(),
        outputs=[progress_indicator],
    )

    # Wire up Step 1: Search Presets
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

    # Wire up Step 2: Preview panel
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

    # Wire up Step 3: Questions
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

    # Wire up Step 3: Apply Refinements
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

    # Wire up Step 4: Export buttons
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
