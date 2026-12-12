import unittest
from unittest.mock import patch

from langchain.messages import AIMessage
from src.utils.objects import Analyst, Perspectives
from src.utils.states import SearchQuery
from main import _run_deep_agent


class GraphTests(unittest.TestCase):
    @patch("builtins.input", return_value="")
    @patch("src.utils.nodes.get_search")
    @patch("src.utils.nodes.get_llm")
    def test_each_analyst_obeys_turn_limit(self, model, search, _input):
        model, search = model.return_value, search.return_value
        analyst = Analyst(name="Lee", role="Researcher", description="Focus", affiliation="Lab")
        model.with_structured_output.return_value.invoke.side_effect = [
            Perspectives(analysts=[analyst, analyst]),
            *[SearchQuery(search_query="topic") for _ in range(4)],
        ]
        model.invoke.side_effect = lambda messages: AIMessage(content="Text")
        search.invoke.return_value = {"results": [{"url": "url", "content": "data"}]}
        report = _run_deep_agent("topic", 2, 1, "turn-test")
        self.assertEqual(search.invoke.call_count, 4)
        self.assertEqual(report, "Text\n\n---\n\nText\n\n---\n\nText")
