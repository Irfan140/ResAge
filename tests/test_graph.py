import unittest
import tempfile
from io import StringIO
from unittest.mock import patch

from langchain.messages import AIMessage
from langsmith import tracing_context
from src.utils.nodes import search_web
from src.utils.objects import Analyst, Perspectives
from src.utils.states import SearchQuery
from main import _run_deep_agent, _run_create_analysts


def draft(messages):
    request = messages[-1].content
    if request.startswith("Use the interview"):
        return AIMessage(content="Text [1]\n### Sources\n[1] https://example.org")
    if request.startswith("Write a report"):
        return AIMessage(content="Text [1]")
    return AIMessage(content="Text")


class GraphTests(unittest.TestCase):
    @patch("main.require_api_keys", side_effect=AssertionError("unexpected key check"))
    @patch("main._run_graph", return_value={"final_report": "done"})
    @patch("builtins.print")
    def test_completed_cli_resume_needs_no_keys(self, output, graph, keys):
        from main import main
        self.assertEqual(main(["--resume", "saved"]), 0)
        output.assert_called_once_with("done")

    def setUp(self):
        self.enterContext(patch("src.utils.config.OPENAI_API_KEY", "test"))
        self.enterContext(patch("src.utils.config.TAVILY_API_KEY", "test"))
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", RESAGE_DB=f"{folder}/runs.db"))
        self.enterContext(tracing_context(enabled=False))

    @patch("src.utils.nodes.get_llm")
    def test_resume_across_connections(self, model):
        analyst = Analyst(name="Lee", role="Researcher", description="Focus", affiliation="Lab")
        generate = model.return_value.with_structured_output.return_value.invoke
        generate.return_value = Perspectives(analysts=[analyst])
        with patch("builtins.input", side_effect=EOFError), self.assertRaises(EOFError):
            _run_create_analysts("topic", 1, "saved")
        with self.assertRaisesRegex(ValueError, "already exists"):
            _run_create_analysts("different", 1, "saved")
        with patch("builtins.input", return_value=""):
            report = _run_create_analysts(None, 1, "saved")
        self.assertIn("Agent 1", report)
        self.assertEqual(_run_create_analysts(None, 1, "saved"), report)
        generate.assert_called_once()

    @patch("builtins.input", return_value="")
    @patch("src.utils.nodes.get_search")
    @patch("src.utils.nodes.get_llm")
    def test_each_analyst_obeys_turn_limit(self, model, search, _input):
        model, search = model.return_value, search.return_value
        analyst = Analyst(name="Lee", role="Researcher", description="Focus", affiliation="Lab")
        model.with_structured_output.return_value.invoke.side_effect = [
            Perspectives(analysts=[analyst] * 3),
            *[SearchQuery(search_query="topic") for _ in range(2)],
        ]
        model.invoke.side_effect = draft
        search.invoke.return_value = {"results": [{"url": "https://example.org", "content": "data"}]}
        with patch("sys.stderr", new_callable=StringIO) as progress, patch("sys.stdout", new_callable=StringIO) as output:
            report = _run_deep_agent("topic", 2, 1, "turn-test")
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Generating analysts", progress.getvalue())
        self.assertIn("Agent 1 · Searching the web", progress.getvalue())
        self.assertIn("Assembling report", progress.getvalue())
        self.assertEqual(search.invoke.call_count, 2)
        self.assertEqual(report, "Text\n\n---\n\nText [1]\n\n---\n\nText\n\n## Sources\n[1] https://example.org")
        requests = [call.args[0][-1].content for call in model.invoke.call_args_list]
        memos = [request for request in requests if request.startswith("Use the interview")]
        self.assertEqual(len(memos), 2)
        for memo in memos:
            self.assertIn("AI: Text", memo)
            self.assertEqual(memo.count('<Document href="https://example.org">\ndata\n</Document>'), 1)

    @patch("src.utils.nodes.get_search")
    @patch("src.utils.nodes.get_llm")
    def test_search_error_is_not_treated_as_empty_evidence(self, model, search):
        model.return_value.with_structured_output.return_value.invoke.return_value = SearchQuery(
            search_query="topic"
        )
        search.return_value.invoke.return_value = {"error": "unavailable"}
        with self.assertRaisesRegex(RuntimeError, "Tavily"):
            search_web({"messages": []})

    @patch("sys.stderr", new_callable=StringIO)
    @patch("builtins.input", return_value="")
    @patch("src.utils.nodes.get_search")
    @patch("src.utils.nodes.get_llm")
    def test_resume_failed_search(self, model, search, approve, stderr):
        analyst = Analyst(name="Lee", role="Researcher", description="Focus", affiliation="Lab")
        model.return_value.with_structured_output.return_value.invoke.side_effect = [
            Perspectives(analysts=[analyst]), SearchQuery(search_query="topic"),
            SearchQuery(search_query="topic"),
        ]
        model.return_value.invoke.side_effect = draft
        search.return_value.invoke.side_effect = [
            {"error": ValueError("Error 401: denied")},
            {"results": [{"url": "https://example.org", "content": "data"}]},
        ]
        with self.assertRaisesRegex(RuntimeError, "401"):
            _run_deep_agent("topic", 1, 1, "retry")
        report = _run_deep_agent(None, 3, 3, "retry")
        self.assertIn("Text", report)
        approve.assert_called_once()
        self.assertEqual(search.return_value.invoke.call_count, 2)

    @patch("sys.stderr", new_callable=StringIO)
    @patch("builtins.input", return_value="")
    @patch("src.utils.nodes.get_search")
    @patch("src.utils.nodes.get_llm")
    def test_resume_invalid_memo_without_repeating_search(self, model, search, approve, stderr):
        analyst = Analyst(name="Lee", role="Researcher", description="Focus", affiliation="Lab")
        model.return_value.with_structured_output.return_value.invoke.side_effect = [
            Perspectives(analysts=[analyst]), SearchQuery(search_query="topic")
        ]
        search.return_value.invoke.return_value = [{"url": "https://example.org", "content": "data"}]
        model.return_value.invoke.side_effect = [
            AIMessage(content=text) for text in (
                "question", "answer", "Claim [1]\n### Sources\n[1] https://invented.example",
                "Claim [2]\n### Sources\n[1] https://example.org",
            )
        ]
        with self.assertRaisesRegex(ValueError, "Resume to retry"):
            _run_deep_agent("topic", 1, 1, "repair")
        model.return_value.invoke.side_effect = draft
        report = _run_deep_agent(None, 1, 1, "repair")
        self.assertIn("[1] https://example.org", report)
        search.return_value.invoke.assert_called_once()
        approve.assert_called_once()
