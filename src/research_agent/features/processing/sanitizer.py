"""Text sanitization for cleaning XML/MathML artifacts from paper content."""

import html
import re
import unicodedata
from typing import Optional

# Compiled regex patterns for performance
_XML_TAG_PATTERN = re.compile(r"<[^>]+>", re.IGNORECASE)
_MATHML_NAMESPACE_PATTERN = re.compile(
    r"\b(mml|xmlns|http|www|w3|org|xlink|href|mathml)\b",
    re.IGNORECASE,
)
_MULTIPLE_SPACES_PATTERN = re.compile(r"\s+")
_UNICODE_CONTROL_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HTML_ENTITY_PATTERN = re.compile(r"&[a-zA-Z]+;|&#\d+;|&#x[a-fA-F0-9]+;")
# URL pattern to strip embedded URLs from abstracts (e.g., S3 links, DOI links)
_URL_PATTERN = re.compile(
    r'https?://[^\s<>"{}|\\^`\[\]]+',
    re.IGNORECASE,
)


def strip_xml_tags(text: str) -> str:
    """
    Remove all XML/HTML tags from text.

    Args:
        text: Text potentially containing XML/HTML tags

    Returns:
        str: Text with tags removed

    Example:
        >>> strip_xml_tags("<p>Hello <b>World</b></p>")
        "Hello World"
        >>> strip_xml_tags("<mml:math xmlns:mml='...'>x+y</mml:math>")
        "x+y"
    """
    if not text:
        return ""

    return _XML_TAG_PATTERN.sub("", text)


def strip_urls(text: str) -> str:
    """
    Remove URLs from text.

    Strips http/https URLs that may be embedded in abstracts from
    PDF extraction or API responses.

    Args:
        text: Text potentially containing URLs

    Returns:
        str: Text with URLs removed

    Example:
        >>> strip_urls("See https://example.com/paper for details")
        "See  for details"
        >>> strip_urls("Data from https://s3-euw1.amazonaws.com/bucket/file.pdf")
        "Data from "
    """
    if not text:
        return ""

    return _URL_PATTERN.sub("", text)


def strip_mathml_artifacts(text: str) -> str:
    """
    Remove MathML namespace artifacts and related technical terms.

    These artifacts appear when MathML content is incorrectly extracted as text.

    Args:
        text: Text potentially containing MathML artifacts

    Returns:
        str: Cleaned text

    Example:
        >>> strip_mathml_artifacts("Mml Math Inline Formula")
        "Math Inline Formula"
        >>> strip_mathml_artifacts("xmlns http www w3 org")
        ""
    """
    if not text:
        return ""

    # Remove namespace-related artifacts
    cleaned = _MATHML_NAMESPACE_PATTERN.sub("", text)

    # Remove standalone math/formula terms that are likely artifacts
    artifact_terms = [
        r"\bInline\s+Formula\b",
        r"\bmath\b",
        r"\bannotation\b",
        r"\bsemantic\b",
        r"\bmi\b",  # MathML identifier element
        r"\bmo\b",  # MathML operator element
        r"\bmrow\b",  # MathML row element
        r"\bmsup\b",  # MathML superscript
        r"\bmsub\b",  # MathML subscript
        r"\bmfrac\b",  # MathML fraction
    ]

    for pattern in artifact_terms:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    return cleaned


def decode_html_entities(text: str) -> str:
    """
    Decode HTML entities to their character equivalents.

    Args:
        text: Text with HTML entities

    Returns:
        str: Text with entities decoded

    Example:
        >>> decode_html_entities("&amp; &lt; &gt;")
        "& < >"
    """
    if not text:
        return ""

    return html.unescape(text)


def remove_unicode_control_chars(text: str) -> str:
    """
    Remove Unicode control characters that can corrupt text.

    Args:
        text: Text potentially containing control characters

    Returns:
        str: Cleaned text

    Example:
        >>> remove_unicode_control_chars("Hello\\x00World")
        "HelloWorld"
    """
    if not text:
        return ""

    return _UNICODE_CONTROL_PATTERN.sub("", text)


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace: collapse multiple spaces, strip leading/trailing.

    Args:
        text: Text with irregular whitespace

    Returns:
        str: Text with normalized whitespace

    Example:
        >>> normalize_whitespace("  Hello    World  ")
        "Hello World"
    """
    if not text:
        return ""

    return _MULTIPLE_SPACES_PATTERN.sub(" ", text).strip()


def sanitize_text(text: Optional[str], aggressive: bool = False) -> str:
    """
    Apply full text sanitization pipeline.

    Pipeline order:
    1. Strip XML/HTML tags
    2. Strip embedded URLs (S3 links, DOI links from PDF extraction)
    3. Decode HTML entities
    4. Remove Unicode control characters
    5. Normalize Unicode (NFKC - fix encoding issues like Itô)
    6. Strip MathML artifacts (if aggressive)
    7. Normalize escaped newlines (literal backslash-n strings)
    8. Normalize whitespace

    Args:
        text: Text to sanitize
        aggressive: If True, also strip MathML namespace artifacts

    Returns:
        str: Sanitized text

    Example:
        >>> sanitize_text("<p>Deep Learning &amp; AI</p>")
        "Deep Learning & AI"
        >>> sanitize_text("<mml:math>x</mml:math> Mml Xmlns", aggressive=True)
        "x"
        >>> sanitize_text("The\\nthree flat regions")
        "The three flat regions"
    """
    if not text:
        return ""

    # Step 1: Strip XML/HTML tags
    result = strip_xml_tags(text)

    # Step 2: Strip embedded URLs (S3 links, DOI links from PDF extraction)
    result = strip_urls(result)

    # Step 3: Decode HTML entities
    result = decode_html_entities(result)

    # Step 4: Remove Unicode control characters
    result = remove_unicode_control_chars(result)

    # Step 5: Normalize Unicode (fix encoding issues like Itô-integrals)
    result = unicodedata.normalize("NFKC", result)
    # Remove replacement character if present (indicates encoding failure)
    result = result.replace("\ufffd", "")

    # Step 6: Strip MathML artifacts (optional)
    if aggressive:
        result = strip_mathml_artifacts(result)

    # Step 7: Normalize escaped newlines (literal \n strings from some APIs)
    result = result.replace("\\n", " ")

    # Step 8: Normalize whitespace
    result = normalize_whitespace(result)

    return result


def sanitize_title(title: Optional[str]) -> str:
    """
    Sanitize a paper title.

    Uses standard sanitization suitable for titles.

    Args:
        title: Paper title

    Returns:
        str: Sanitized title

    Example:
        >>> sanitize_title("<title>Deep Learning: A Survey</title>")
        "Deep Learning: A Survey"
    """
    return sanitize_text(title, aggressive=False)


def sanitize_abstract(abstract: Optional[str]) -> str:
    """
    Sanitize a paper abstract.

    Uses aggressive sanitization to remove MathML artifacts.

    Args:
        abstract: Paper abstract

    Returns:
        str: Sanitized abstract

    Example:
        >>> sanitize_abstract("We propose <mml:math>x+y</mml:math> methods.")
        "We propose x+y methods."
    """
    return sanitize_text(abstract, aggressive=True)


def is_text_clean(text: str) -> bool:
    """
    Check if text is clean of XML/MathML artifacts.

    Useful for validation and testing.

    Args:
        text: Text to check

    Returns:
        bool: True if text appears clean

    Example:
        >>> is_text_clean("Deep Learning Methods")
        True
        >>> is_text_clean("Mml Math Inline Formula")
        False
    """
    if not text:
        return True

    # Check for XML tags
    if _XML_TAG_PATTERN.search(text):
        return False

    # Check for MathML namespace artifacts
    artifact_words = {"mml", "xmlns", "xlink", "mathml"}
    words = set(text.lower().split())
    if words & artifact_words:
        return False

    return True
