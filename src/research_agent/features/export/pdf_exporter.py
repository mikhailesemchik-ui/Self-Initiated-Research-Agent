"""PDF export functionality for research reports."""

from pathlib import Path

from markdown_pdf import MarkdownPdf, Section

from .markdown_exporter import export_synthesis_to_markdown


def export_to_pdf(markdown_path: str, output_path: str) -> str:
    """
    Convert markdown file to PDF using markdown-pdf library.

    Args:
        markdown_path: Path to markdown file
        output_path: Path to save PDF file

    Returns:
        Path to created PDF file

    Raises:
        RuntimeError: If PDF conversion fails
        FileNotFoundError: If markdown file does not exist
    """
    md_path = Path(markdown_path)
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {markdown_path}")

    pdf_path = Path(output_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Read markdown content
        markdown_content = md_path.read_text(encoding="utf-8")

        # Create PDF converter
        pdf = MarkdownPdf(toc_level=3)
        pdf.add_section(Section(markdown_content))
        pdf.save(str(pdf_path))

    except Exception as e:
        raise RuntimeError(f"PDF conversion failed: {e}") from e

    return str(pdf_path.absolute())


def export_synthesis_to_pdf(
    scored_papers,
    clusters,
    query: str,
    synthesis: str,
    gaps: str,
    output_path: str,
    year_min: int = None,
    year_max: int = None,
    weight_rel: float = None,
    weight_recency: float = None,
    weight_cite: float = None,
) -> str:
    """
    Export synthesis report directly to PDF.

    Creates a temporary markdown file and converts it to PDF.

    Args:
        scored_papers: List of scored papers
        clusters: List of topic clusters
        query: Original search query
        synthesis: Synthesis markdown content
        gaps: Research gaps markdown content
        output_path: Path to save PDF file
        year_min: Minimum year filter (P1-11 fix)
        year_max: Maximum year filter (P1-11 fix)
        weight_rel: Relevance weight used (P1-11 fix)
        weight_recency: Recency weight used (P1-11 fix)
        weight_cite: Citation weight used (P1-11 fix)

    Returns:
        Path to created PDF file

    Raises:
        RuntimeError: If PDF conversion fails
    """
    import tempfile

    # Create temporary markdown file
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False, encoding="utf-8"
    ) as tmp:
        tmp_md_path = tmp.name

    try:
        # Export to markdown (P1-11 fix: pass search/ranking params)
        export_synthesis_to_markdown(
            scored_papers=scored_papers,
            clusters=clusters,
            query=query,
            synthesis=synthesis,
            gaps=gaps,
            output_path=tmp_md_path,
            year_min=year_min,
            year_max=year_max,
            weight_rel=weight_rel,
            weight_recency=weight_recency,
            weight_cite=weight_cite,
        )

        # Convert to PDF
        pdf_path = export_to_pdf(tmp_md_path, output_path)

        return pdf_path

    finally:
        # Clean up temporary file
        Path(tmp_md_path).unlink(missing_ok=True)
