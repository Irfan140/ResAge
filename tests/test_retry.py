import unittest
from unittest.mock import patch

from src.utils.nodes import _search_results


@patch("src.utils.nodes.time.sleep")
@patch("src.utils.nodes.get_search")
class RetryTests(unittest.TestCase):
    def test_recovers_from_rate_limit_and_timeout(self, search, sleep):
        search.return_value.invoke.side_effect = [
            {"error": ValueError("Error 429: busy")}, TimeoutError(), {"results": ["ok"]}
        ]
        self.assertEqual(_search_results("topic"), ["ok"])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])

    def test_permanent_error(self, search, sleep):
        search.return_value.invoke.return_value = {"error": ValueError("Error 401: denied")}
        with self.assertRaisesRegex(RuntimeError, "401"):
            _search_results("topic")
        sleep.assert_not_called()

    def test_stops_after_three_attempts(self, search, sleep):
        search.return_value.invoke.side_effect = ConnectionError()
        with self.assertRaisesRegex(RuntimeError, "Tavily"):
            _search_results("topic")
        self.assertEqual(search.return_value.invoke.call_count, 3)
