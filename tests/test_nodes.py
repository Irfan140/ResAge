import unittest

from src.utils.nodes import finalize_report


class ReportTests(unittest.TestCase):
    def assemble(self, body):
        return finalize_report({
            "introduction": "Intro", "content": body, "conclusion": "End"
        })["final_report"]

    def test_preserves_text_ending_in_heading_characters(self):
        self.assertEqual(self.assemble("## Insights\nInsights"),
                         "Intro\n\n---\n\nInsights\n\n---\n\nEnd")

    def test_moves_only_the_sources_heading(self):
        body = "## Insights\r\n### Sources in context\r\n## Sources  \r\n[1] Insights"
        self.assertEqual(self.assemble(body),
                         "Intro\n\n---\n\n### Sources in context\n\n---\n\nEnd\n\n## Sources\n[1] Insights")
