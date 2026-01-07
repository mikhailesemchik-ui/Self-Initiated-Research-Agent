"""Tests for text sanitization module."""

import pytest

from ..sanitizer import (
    decode_html_entities,
    is_text_clean,
    normalize_whitespace,
    remove_unicode_control_chars,
    sanitize_abstract,
    sanitize_text,
    sanitize_title,
    strip_mathml_artifacts,
    strip_xml_tags,
)


class TestStripXmlTags:
    """Tests for XML/HTML tag stripping."""

    def test_strips_simple_html_tags(self):
        """Test stripping simple HTML tags."""
        result = strip_xml_tags("<p>Hello World</p>")
        assert result == "Hello World"

    def test_strips_nested_tags(self):
        """Test stripping nested HTML tags."""
        result = strip_xml_tags("<div><p>Hello <b>World</b></p></div>")
        assert result == "Hello World"

    def test_strips_mathml_tags(self):
        """Test stripping MathML tags."""
        result = strip_xml_tags("<mml:math xmlns:mml='http://...'>x+y</mml:math>")
        assert result == "x+y"

    def test_strips_self_closing_tags(self):
        """Test stripping self-closing tags."""
        result = strip_xml_tags("Hello<br/>World")
        assert result == "HelloWorld"

    def test_preserves_text_without_tags(self):
        """Test that plain text is preserved."""
        result = strip_xml_tags("Hello World")
        assert result == "Hello World"

    def test_handles_empty_string(self):
        """Test handling empty string."""
        result = strip_xml_tags("")
        assert result == ""

    def test_handles_none_like_empty(self):
        """Test that None returns empty string."""
        result = strip_xml_tags(None)
        assert result == ""


class TestStripMathmlArtifacts:
    """Tests for MathML artifact removal."""

    def test_removes_mml_artifacts(self):
        """Test removal of 'mml' artifacts."""
        result = strip_mathml_artifacts("Mml Math Inline Formula")
        # Should remove mml and Inline Formula
        cleaned = normalize_whitespace(result)
        assert "Mml" not in cleaned and "mml" not in cleaned

    def test_removes_xmlns_artifacts(self):
        """Test removal of 'xmlns' artifacts."""
        result = strip_mathml_artifacts("xmlns http www w3 org")
        cleaned = normalize_whitespace(result)
        assert cleaned == ""

    def test_preserves_normal_text(self):
        """Test that normal text is preserved."""
        result = strip_mathml_artifacts("Deep Learning for Image Classification")
        cleaned = normalize_whitespace(result)
        assert cleaned == "Deep Learning for Image Classification"

    def test_handles_mixed_content(self):
        """Test handling mixed content with artifacts."""
        result = strip_mathml_artifacts("Deep Learning mml xmlns methods")
        cleaned = normalize_whitespace(result)
        assert "Deep Learning" in cleaned
        assert "methods" in cleaned
        assert "mml" not in cleaned.lower()


class TestDecodeHtmlEntities:
    """Tests for HTML entity decoding."""

    def test_decodes_named_entities(self):
        """Test decoding named HTML entities."""
        result = decode_html_entities("&amp; &lt; &gt;")
        assert result == "& < >"

    def test_decodes_numeric_entities(self):
        """Test decoding numeric entities."""
        result = decode_html_entities("&#65; &#x41;")
        assert result == "A A"

    def test_preserves_normal_text(self):
        """Test that normal text is preserved."""
        result = decode_html_entities("Hello World")
        assert result == "Hello World"


class TestRemoveUnicodeControlChars:
    """Tests for Unicode control character removal."""

    def test_removes_null_byte(self):
        """Test removal of null byte."""
        result = remove_unicode_control_chars("Hello\x00World")
        assert result == "HelloWorld"

    def test_preserves_normal_whitespace(self):
        """Test that normal whitespace is preserved."""
        result = remove_unicode_control_chars("Hello World\n\t")
        assert result == "Hello World\n\t"

    def test_removes_multiple_control_chars(self):
        """Test removal of multiple control characters."""
        result = remove_unicode_control_chars("\x00Hello\x01World\x1f")
        assert result == "HelloWorld"


class TestNormalizeWhitespace:
    """Tests for whitespace normalization."""

    def test_collapses_multiple_spaces(self):
        """Test collapsing multiple spaces."""
        result = normalize_whitespace("Hello    World")
        assert result == "Hello World"

    def test_strips_leading_trailing(self):
        """Test stripping leading/trailing whitespace."""
        result = normalize_whitespace("  Hello World  ")
        assert result == "Hello World"

    def test_handles_tabs_newlines(self):
        """Test handling tabs and newlines."""
        result = normalize_whitespace("Hello\t\nWorld")
        assert result == "Hello World"

    def test_handles_empty_string(self):
        """Test handling empty string."""
        result = normalize_whitespace("")
        assert result == ""


class TestSanitizeText:
    """Tests for full sanitization pipeline."""

    def test_sanitizes_html_content(self):
        """Test sanitizing HTML content."""
        result = sanitize_text("<p>Deep Learning &amp; AI</p>")
        assert result == "Deep Learning & AI"

    def test_sanitizes_mathml_with_aggressive(self):
        """Test aggressive sanitization removes MathML artifacts."""
        result = sanitize_text("<mml:math>x</mml:math> Mml Xmlns", aggressive=True)
        cleaned = result.strip()
        assert "Mml" not in cleaned and "Xmlns" not in cleaned
        assert "x" in cleaned

    def test_non_aggressive_preserves_words(self):
        """Test non-aggressive mode preserves potential false positives."""
        result = sanitize_text("The mml format is interesting", aggressive=False)
        assert "mml" in result

    def test_handles_none(self):
        """Test handling None input."""
        result = sanitize_text(None)
        assert result == ""

    def test_handles_complex_content(self):
        """Test handling complex mixed content."""
        text = "<title>Deep &amp; Shallow Learning</title>  with  spaces"
        result = sanitize_text(text)
        assert result == "Deep & Shallow Learning with spaces"


class TestSanitizeTitle:
    """Tests for title sanitization."""

    def test_sanitizes_title_tags(self):
        """Test sanitizing title with HTML tags."""
        result = sanitize_title("<title>Deep Learning: A Survey</title>")
        assert result == "Deep Learning: A Survey"

    def test_preserves_colons_and_punctuation(self):
        """Test that colons and punctuation are preserved."""
        result = sanitize_title("Machine Learning: Methods & Applications")
        assert result == "Machine Learning: Methods & Applications"


class TestSanitizeAbstract:
    """Tests for abstract sanitization."""

    def test_sanitizes_mathml_in_abstract(self):
        """Test sanitizing MathML content in abstract."""
        result = sanitize_abstract("We propose <mml:math>x+y</mml:math> methods.")
        assert "mml" not in result.lower()
        assert "x+y" in result

    def test_removes_namespace_artifacts(self):
        """Test removal of namespace artifacts from abstract."""
        abstract = "Mml Math Inline Formula deep learning approach"
        result = sanitize_abstract(abstract)
        assert "deep learning approach" in result
        assert "Mml" not in result


class TestIsTextClean:
    """Tests for text cleanliness validation."""

    def test_clean_text_is_clean(self):
        """Test that clean text is identified as clean."""
        assert is_text_clean("Deep Learning Methods") is True

    def test_text_with_tags_not_clean(self):
        """Test that text with tags is not clean."""
        assert is_text_clean("<p>Hello</p>") is False

    def test_text_with_mml_not_clean(self):
        """Test that text with MathML artifacts is not clean."""
        assert is_text_clean("Mml Math Inline Formula") is False

    def test_text_with_xmlns_not_clean(self):
        """Test that text with xmlns is not clean."""
        assert is_text_clean("xmlns namespace declaration") is False

    def test_empty_text_is_clean(self):
        """Test that empty text is considered clean."""
        assert is_text_clean("") is True

    def test_normal_math_word_is_clean(self):
        """Test that 'math' as a normal word is clean."""
        # Note: the implementation checks for specific artifact words
        # 'math' alone is not in the artifact list
        assert is_text_clean("I study math") is True
