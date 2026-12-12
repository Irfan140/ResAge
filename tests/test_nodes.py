import unittest

from src.utils.nodes import _genericize_analyst, finalize_report
from src.utils.objects import Analyst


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


class AnalystTests(unittest.TestCase):
    def rename(self, name, description):
        analyst = Analyst(name=name, role="Researcher", description=description, affiliation="Lab")
        return _genericize_analyst(analyst, 0).description

    def test_replaces_names_without_changing_words(self):
        self.assertEqual(self.rename("Li", "Dr. Li studies Linux with Li."),
                         "Agent 1 studies Linux with Agent 1.")

    def test_does_not_replace_new_name_again(self):
        self.assertEqual(self.rename("Agent 5", "Agent 5 studies AI."),
                         "Agent 1 studies AI.")
