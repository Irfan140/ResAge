import unittest

from src.utils.citations import prepare_memos
from src.utils.nodes import finalize_report


class CitationTests(unittest.TestCase):
    def test_local_numbers_and_shared_urls(self):
        memos, sources = prepare_memos([
            "Ethics [1][4]\n### Sources\n[1] https://a\n[4] https://shared",
            "Technology [1, 2]\n### Sources\n[1] https://b\n[2] [Paper](https://shared)",
            "Economics [1]\n### Sources\n[1] https://c",
        ])
        self.assertEqual(memos, "Ethics [1][2]\n\nTechnology [3][2]\n\nEconomics [4]")
        self.assertEqual(sources, ["https://a", "https://shared", "https://b", "https://c"])

    def test_report_reorders_and_omits_sources(self):
        result = finalize_report({
            "introduction": "Intro", "conclusion": "End",
            "content": "## Insights\nA [3][1]. B [3].\n## Sources\n[1] wrong",
            "report_sources": ["https://a", "https://unused", "https://b"],
        })["final_report"]
        self.assertIn("A [1][2]. B [1].", result)
        self.assertTrue(result.endswith("## Sources\n[1] https://b  \n[2] https://a"))

    def test_ambiguous_and_missing_references_fail(self):
        for memo in ["A [2]\n### Sources\n[1] https://a",
                     "A [1]\n### Sources\n[1] https://a\n[1] https://b"]:
            with self.assertRaises(ValueError):
                prepare_memos([memo])
