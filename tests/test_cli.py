import unittest
from unittest.mock import patch

from main import main, _parse_args


class CliTests(unittest.TestCase):
    @patch("sys.stderr")
    def test_reject_invalid_inputs(self, stderr):
        for option, value in [("--topic", " "), ("--max-analysts", "0"), ("--max-turns", "-1"), ("--max-analysts", "11"), ("--max-turns", "11")]:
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

    def test_checkpoint_and_aliases_are_protected(self):
        import tempfile
        from pathlib import Path
        from main import _check_output

        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "db"
            db.touch()
            alias = Path(folder) / "link"
            alias.hardlink_to(db)
            with patch.dict("os.environ", RESAGE_DB=str(db)):
                for output in (db, alias, str(db) + "-wal", str(db) + "-shm", str(db) + "-journal"):
                    with self.assertRaises(ValueError):
                        _check_output(output)
                _check_output(Path(folder) / "report.md")
