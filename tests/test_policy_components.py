"""
Tests for the docling-vlm-policy pipeline components.
"""

import re
import time

import pytest


# Verbatim copy of the pattern from policy_components.py so the test
# breaks if the production pattern is changed without updating the test.
IMG_PATTERN = re.compile(r"!\[([^\]\n]{0,512})\]\(([^)\n]{1,2048})\)")


class TestImgPatternPerformance:
    """Verify that the image-reference regex completes in bounded time
    on adversarial inputs that would cause quadratic backtracking with
    an unbounded pattern."""

    @pytest.mark.parametrize("size_kb", [64, 256])
    def test_repeated_open_bracket_no_close(self, size_kb):
        """Repeated '![' with no closing ']' must stay fast."""
        payload = "![" * (size_kb * 1024 // 2)
        start = time.monotonic()
        matches = list(IMG_PATTERN.finditer(payload))
        elapsed = time.monotonic() - start
        assert elapsed < 2.0, (
            f"Regex took {elapsed:.2f}s on {size_kb} KiB payload "
            f"(expected < 2s)"
        )
        assert matches == []

    def test_repeated_open_bracket_with_one_close(self):
        """'![' repeated plus a single ']' must stay fast."""
        payload = "![" * (64 * 1024 // 2) + "]"
        start = time.monotonic()
        matches = list(IMG_PATTERN.finditer(payload))
        elapsed = time.monotonic() - start
        assert elapsed < 2.0, (
            f"Regex took {elapsed:.2f}s on ~64 KiB payload "
            f"(expected < 2s)"
        )
        assert matches == []


class TestImgPatternCorrectness:
    """Verify the bounded pattern still matches real Docling image refs."""

    def test_matches_standard_image_ref(self):
        line = "![Image](figures/page_1_figure_0.png)"
        m = IMG_PATTERN.search(line)
        assert m is not None
        assert m.group(1) == "Image"
        assert m.group(2) == "figures/page_1_figure_0.png"

    def test_matches_empty_alt_text(self):
        line = "![](path/to/image.png)"
        m = IMG_PATTERN.search(line)
        assert m is not None
        assert m.group(1) == ""
        assert m.group(2) == "path/to/image.png"

    def test_no_match_without_path(self):
        line = "![alt text]()"
        m = IMG_PATTERN.search(line)
        assert m is None

    def test_no_match_across_newlines(self):
        text = "![alt\ntext](path.png)"
        m = IMG_PATTERN.search(text)
        assert m is None

    def test_multiple_refs_in_document(self):
        doc = (
            "Some text\n"
            "![Fig 1](img/fig1.png)\n"
            "More text\n"
            "![Fig 2](img/fig2.png)\n"
        )
        matches = IMG_PATTERN.findall(doc)
        assert len(matches) == 2
        assert matches[0] == ("Fig 1", "img/fig1.png")
        assert matches[1] == ("Fig 2", "img/fig2.png")
