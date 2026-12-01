# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
import copy
import json
from pathlib import Path
import tempfile
import unittest

from check_request_log import inspect, read_request


class RequestLogTest(unittest.TestCase):
    def setUp(self):
        self.events = [
            ("request_queued", {"mode": "spec", "prompt_tokens": 3, "max_tokens": 3}),
            ("kv_layout", {"mode": "spec", "capacity": 10, "tmax": 4, "visits": [
                {"visit": 0, "slot": 1, "layer": 1, "core_pass": 0, "physical_rows": 10, "kv": "e4m3", "window": 0},
                {"visit": 1, "slot": 3, "layer": 1, "core_pass": 1, "physical_rows": 10, "kv": "e4m3", "window": 0},
            ]}),
            ("prefill_block", {"block": 0, "begin": 0, "rows": 3, "target_path": "graph",
                               "target_graph_launches": 1, "draft_graph_launches": 1,
                               "target_consumed_end": 3, "committed_end": 3, "cancelled_before": None}),
            ("spec_prime", {"next_anchor_pos": 3, "graph_launches": 1}),
            ("verify_commit", {"begin": 3, "target_consumed_end": 7, "committed_end": 5,
                               "accepted_drafts": 1, "next_anchor_pos": 5, "returned_tokens": 2, "graph_launches": 1}),
            ("request_end", {"finish": "length", "phase": "worker", "committed_end": 5, "worker_enqueued_tokens": 3}),
        ]

    def check_file(self, events):
        rows = [dict(boot="0000000000000003", request_id="cmpl-1", version=1, event=n, data=d, elapsed_us=i)
                for i, (n, d) in enumerate(events)]
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "events.jsonl"
            f.write_text("\n".join(map(json.dumps, rows)))
            return inspect(read_request(f, "cmpl-1"))

    def test_last_emitted_anchor_has_not_been_consumed_by_committed_kv(self):
        end = self.check_file(self.events)
        last_emitted_pos = 3 + end["worker_enqueued_tokens"] - 1
        self.assertEqual(last_emitted_pos, end["committed_end"])
        self.assertEqual(end["verify_rounds"], 1)

    def test_reject_inconsistent_commit_replayed_launch_and_merged_visit(self):
        for mutation in ("include_anchor", "repeat_verify", "two_launches", "lose_pass"):
            events = copy.deepcopy(self.events)
            with self.subTest(mutation=mutation):
                if mutation == "include_anchor":
                    events[4][1]["committed_end"] = 6
                elif mutation == "repeat_verify":
                    events.insert(4, copy.deepcopy(events[4]))
                elif mutation == "two_launches":
                    events[2][1]["target_graph_launches"] = 2
                else:
                    events[1][1]["visits"][1]["core_pass"] = 0
                with self.assertRaises(ValueError):
                    self.check_file(events)

    def test_normal_finish_requires_complete_prefill_and_spec_prime(self):
        for mode in ("plain", "spec"):
            for finish in ("stop", "length"):
                events = copy.deepcopy(self.events[:2] + self.events[-1:])
                events[0][1]["mode"] = events[1][1]["mode"] = mode
                events[-1][1].update(finish=finish, committed_end=0, worker_enqueued_tokens=0)
                with self.subTest(mode=mode, finish=finish), self.assertRaisesRegex(ValueError, "complete prefill"):
                    self.check_file(events)
        events = copy.deepcopy(self.events[:3] + self.events[-1:])
        events[-1][1].update(finish="stop", committed_end=3, worker_enqueued_tokens=0)
        with self.assertRaisesRegex(ValueError, "first draft"):
            self.check_file(events)

    def test_in_room_length_must_enqueue_full_budget(self):
        events = copy.deepcopy(self.events)
        events[-1][1]["worker_enqueued_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "budget"):
            self.check_file(events)

    def test_first_sampled_token_may_stop_without_emitting_or_verifying(self):
        for mode in ("plain", "spec"):
            events = copy.deepcopy(self.events[:4] + self.events[-1:])
            events[0][1]["mode"] = events[1][1]["mode"] = mode
            if mode == "plain":
                events[2][1]["draft_graph_launches"] = 0
                events.pop(3)
            events[-1][1].update(finish="stop", committed_end=3, worker_enqueued_tokens=0)
            with self.subTest(mode=mode):
                self.assertEqual(self.check_file(events)["verify_rounds"], 0)

    def test_empty_work_and_failure_before_layout_are_valid(self):
        for update, finish in (({"max_tokens": 0}, "length"), ({"prompt_tokens": 0}, "length"), ({}, "error")):
            events = copy.deepcopy(self.events[:1] + self.events[-1:])
            events[0][1].update(update)
            events[-1][1].update(finish=finish, committed_end=0, worker_enqueued_tokens=0)
            with self.subTest(update=update, finish=finish):
                self.assertEqual(self.check_file(events)["finish"], finish)

    def test_error_may_end_with_partial_prefill(self):
        events = copy.deepcopy(self.events[:3] + self.events[-1:])
        events[2][1].update(rows=1, target_consumed_end=1, committed_end=1)
        events[-1][1].update(finish="error", committed_end=1, worker_enqueued_tokens=0)
        self.assertEqual(self.check_file(events)["committed_end"], 1)

    def test_target_can_consume_before_cancel_prevents_commit_and_draft(self):
        events = self.events[:3] + [self.events[-1]]
        events[2][1].update(cancelled_before="draft", committed_end=0, draft_graph_launches=0)
        events[-1][1].update(finish="cancelled", committed_end=0, worker_enqueued_tokens=0)
        self.assertEqual(self.check_file(events)["committed_end"], 0)


if __name__ == "__main__":
    unittest.main()
