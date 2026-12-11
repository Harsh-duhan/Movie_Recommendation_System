import unittest

from core_code import clean_response


class CleanResponseTests(unittest.TestCase):
    def test_removes_internal_citations_and_formats_source_links(self) -> None:
        response = (
            "## Latest releases\n\n"
            "**Example Film** [0L2+L4] is out now.\n\n"
            "Source: [Release details](https://example.com/release)"
        )

        self.assertEqual(
            clean_response(response),
            "Latest releases\n\n"
            "Example Film is out now.\n\n"
            "Source: Release details (https://example.com/release)",
        )

    def test_preserves_ordinary_bracketed_text(self) -> None:
        self.assertEqual(
            clean_response("The film [1984] is a classic."),
            "The film [1984] is a classic.",
        )


if __name__ == "__main__":
    unittest.main()
