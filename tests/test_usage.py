import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

from src.utils.usage import estimate_cost, record_usage


@patch.dict("os.environ", {}, clear=True)
class UsageTests(unittest.TestCase):
    def setUp(self):
        self.tokens = {"input_tokens": 1000, "output_tokens": 100,
                       "input_token_details": {"cache_read": 200}}

    def test_pricing(self):
        self.assertAlmostEqual(estimate_cost(self.tokens, "gpt-4o"), 0.00325)
        self.assertIsNone(estimate_cost(self.tokens, "unknown"))
        with patch.dict("os.environ", INPUT_USD_PER_MILLION="2", OUTPUT_USD_PER_MILLION="5"):
            self.assertAlmostEqual(estimate_cost(self.tokens, "custom"), 0.0025)

    @patch("src.utils.usage.OPENAI_MODEL", "gpt-4o")
    def test_resumed_thread_totals(self):
        with closing(sqlite3.connect(":memory:")) as db:
            record_usage(db, "run", {"model": self.tokens})
            self.assertIsNone(record_usage(db, "other", {}))
            summary = record_usage(db, "run", {"model": self.tokens})
            self.assertIn("2,000 input + 200 output", summary)
            self.assertIn("$0.006500", summary)
