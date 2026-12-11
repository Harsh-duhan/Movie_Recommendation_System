import unittest

from core_code import clean_response


class CleanResponseTests(unittest.TestCase):
    def test_removes_search_artifacts_and_preserves_release_structure(self) -> None:
        response = (
            "## Latest releases\n\n"
            "**Movies**\n"
            "- **Example Film** [0L2+L4] - December 12, 2026.\n\n"
            "## Sources\n"
            "- Release details: https://example.com/release\n"
            "- www.example.org/article"
        )

        self.assertEqual(
            clean_response(response),
            "Latest releases\n\n"
            "Movies\n"
            "- Example Film - December 12, 2026.",
        )

    def test_preserves_ordinary_bracketed_text(self) -> None:
        self.assertEqual(
            clean_response("The film [1984] is a classic."),
            "The film [1984] is a classic.",
        )

    def test_removes_inline_urls_without_leaving_punctuation_artifacts(self) -> None:
        self.assertEqual(
            clean_response("Read more at https://example.com/movie."),
            "",
        )

    def test_removes_stray_escape_before_release_number(self) -> None:
        self.assertEqual(clean_response(r"\14th release"), "14th release")

    def test_formats_release_tables_as_readable_lists(self) -> None:
        response = (
            "## Movies - December 2026\u202f\n"
            "| Release Date | Title | Platform / Note |\n"
            "|--------------|-------|-----------------|\n"
            "| Dec 2 | The Man with the Bag | Streaming |\n"
            "| Dec 4 | Example Film [0L2+L4] | Theatrical |\n"
            "\nThese are the confirmed releases gathered from recent release calendars."
        )

        self.assertEqual(
            clean_response(response),
            "Movies - December 2026\n"
            "- Dec 2: The Man with the Bag (Streaming)\n"
            "- Dec 4: Example Film (Theatrical)",
        )


if __name__ == "__main__":
    unittest.main()
