import unittest
from unittest.mock import patch

import requests

from src.utils.nodes import _search_results


def failure(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(response=response)


@patch("src.utils.nodes.time.sleep")
@patch("src.utils.models.requests.post")
class RetryTests(unittest.TestCase):
    def test_recovers_from_rate_limit_and_timeout(self, post, sleep):
        post.return_value.json.return_value = {"results": ["ok"]}
        post.side_effect = [failure(429), requests.Timeout(), post.return_value]
        self.assertEqual(_search_results("topic"), ["ok"])
        self.assertEqual(post.call_args.kwargs["timeout"], (5, 30))
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])

    def test_permanent_error(self, post, sleep):
        post.return_value.raise_for_status.side_effect = failure(401)
        with self.assertRaisesRegex(RuntimeError, "401"):
            _search_results("topic")
        sleep.assert_not_called()

    def test_stops_after_three_attempts(self, post, sleep):
        post.side_effect = requests.ConnectionError()
        with self.assertRaisesRegex(RuntimeError, "Tavily"):
            _search_results("topic")
        self.assertEqual(post.call_count, 3)
