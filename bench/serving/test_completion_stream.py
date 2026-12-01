# SPDX-License-Identifier: Apache-2.0
from email.message import Message
import io
import json
import unittest
from unittest.mock import patch

from completion_stream import measure


def choice(text="", finish=None):
    return {"choices": [{"index": 0, "text": text, "finish_reason": finish}]}


BODY = {"prompt": [4, 5, 6], "max_tokens": 8}
CONTENT = [choice("several tokens in one event"), choice("last")]
FINISH = choice(finish="length")
USAGE = {"prompt_tokens": 3, "completion_tokens": 8, "total_tokens": 11}


class CompletionStreamTest(unittest.TestCase):
    def measure(self, events, times=None):
        raw = [e if isinstance(e, str) else "data: " + json.dumps(e) + "\n\n" for e in events]
        response = io.BytesIO("".join(raw).encode())
        response.headers = Message()
        response.headers["Content-Type"] = "text/event-stream; charset=UTF-8"
        with patch("completion_stream.urllib.request.urlopen", return_value=response):
            if times is None:
                return measure("http://127.0.0.1", BODY)
            with patch("completion_stream.time.perf_counter", side_effect=times):
                return measure("http://127.0.0.1", BODY)

    def test_astral_vllm_separate_usage_and_delayed_eof(self):
        result = self.measure(
            CONTENT + [FINISH, {"choices": [], "usage": USAGE}, "data: [DONE]\n\n"],
            times=[0, 1, 2, 3, 4, 9],
        )
        self.assertEqual(result["n"], 8)
        self.assertEqual(result["chunks"], 2)
        self.assertEqual(result["decode_tps"], 7)
        self.assertEqual(result["ttft_ms"], 1000)
        self.assertEqual(result["last_content_ms"], 2000)
        self.assertEqual(result["eof_ms"], 9000)

    def test_llama_cpp_usage_on_finish(self):
        result = self.measure([CONTENT[0], {**choice("tail", "length"), "usage": USAGE}, "data: [DONE]\r\n\r\n"])
        self.assertEqual(result["n"], 8)
        self.assertEqual(result["chunks"], 2)

    def test_rejects_incomplete_or_unmatched_workloads(self):
        valid_end = [FINISH, {"choices": [], "usage": USAGE}, "data: [DONE]\n\n"]
        for suffix, message in [
            ([{"error": {"type": "server_error"}}, "data: [DONE]\n\n"], "SSE error"),
            (["event: error\ndata: stream failed\n\n"], "SSE error"),
            (["data: [DONE]\n\n"], "without finish"),
            ([FINISH, "data: [DONE]\n\n"], "without usage"),
            (valid_end[:-1], "without finish"),
            (valid_end[:2] + ["data: [DONE]\n"], "inside an SSE event"),
            ([choice(finish="stop"), *valid_end[1:]], "unexpected finish"),
            ([FINISH, {"choices": [], "usage": {**USAGE, "completion_tokens": 7}}, valid_end[-1]], "completion_tokens=7"),
            ([FINISH, {"choices": [], "usage": {**USAGE, "prompt_tokens": 4}}, valid_end[-1]], "prompt_tokens=4"),
            ([*valid_end[:2], *valid_end[1:]], "exactly one terminal usage"),
            ([*valid_end, CONTENT[0]], "after \\[DONE\\]"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.measure(CONTENT + suffix)


if __name__ == "__main__":
    unittest.main()
