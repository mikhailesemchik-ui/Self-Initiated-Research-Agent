"""PDF export functionality for research reports."""

import subprocess
from pathlib import Path

from .markdown_exporter import export_synthesis_to_markdown


def export_to_pdf(markdown_path: str, output_path: str) -> str:
    """
    Convert markdown file to PDF using markdown-pdf.

    Args:
        markdown_path: Path to markdown file
        output_path: Path to save PDF file

    Returns:
        Path to created PDF file

    Raises:
        RuntimeError: If markdown-pdf is not installed or conversion fails
        FileNotFoundError: If markdown file does not exist
    """
    md_path = Path(markdown_path)
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {markdown_path}")

    pdf_path = Path(output_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        result = subprocess.run(
            ["markdown-pdf", str(md_path), "-o", str(pdf_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "markdown-pdf is not installed. Install it with: npm install -g markdown-pdf"
        ) from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"PDF conversion failed: {e.stderr}") from e

    return str(pdf_path.absolute())


def export_synthesis_to_pdf(
    scored_papers,
    clusters,
    query: str,
    synthesis: str,
    gaps: str,
    output_path: str,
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
        # Export to markdown
        export_synthesis_to_markdown(
            scored_papers=scored_papers,
            clusters=clusters,
            query=query,
            synthesis=synthesis,
            gaps=gaps,
            output_path=tmp_md_path,
        )

        # Convert to PDF
        pdf_path = export_to_pdf(tmp_md_path, output_path)

        return pdf_path

    finally:
        # Clean up temporary file
        Path(tmp_md_path).unlink(missing_ok=True)
