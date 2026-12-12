import unittest
from unittest.mock import patch

from main import main, _parse_args


class CliTests(unittest.TestCase):
    @patch("sys.stderr")
    def test_reject_invalid_inputs(self, stderr):
        for option, value in [("--topic", " "), ("--max-analysts", "0"), ("--max-turns", "-1")]:
            with self.subTest(option=option), self.assertRaises(SystemExit) as error:
                _parse_args(["--topic", "topic", option, value])
            self.assertEqual(error.exception.code, 2)

    @patch("src.utils.config.OPENAI_API_KEY", "test")
    @patch("src.utils.config.TAVILY_API_KEY", "")
    @patch("main._run_create_analysts", return_value="Analysts")
    @patch("sys.stderr")
    @patch("builtins.print")
    def test_only_reports_require_search(self, output, stderr, analysts):
        self.assertEqual(main(["--topic", "test", "--graph", "create_analysts"]), 0)
        analysts.assert_called_once()
        self.assertEqual(main(["--topic", "test"]), 1)
