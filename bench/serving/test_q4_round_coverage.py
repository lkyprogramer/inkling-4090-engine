# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from q4_round_coverage import summarize


def trace(mode="spec", *, rid="private-id", boot="boot", **values):
    data = dict(phase="worker", finish="stop", mode=mode, rounds=0, accepted=0)
    data.update(values)
    return [json.dumps(dict(version=1, event=event, boot=boot, request_id=rid, data=d))
            for event, d in [("request_queued", {}), ("request_prompt", {"prompt": [862137]}),
                             ("request_end", data)]]


class Coverage(unittest.TestCase):
    def test_conditional_depth_and_censored_tail(self):
        rows = [[0, [7, 8, 9], 1, 1, 0, 1, 0],
                [2, [1, 2, 3], 3, 3, 1, 1, 0, 1],
                [6, [1, 2, 3], 2, 1, 1, 1, 0]]
        report = summarize(trace(round_log=rows, rounds=3, accepted=6, merged=[2, 5, 12, 3]), 1)
        mode = report["modes"]["spec"]
        self.assertEqual([mode[k] for k in ("verified_drafts", "kept_drafts", "trimmed_drafts",
                                           "moving_rounds", "merged_member_rounds", "left_out_drafts")],
                         [9, 5, 1, 1, 2, 3])
        b, = mode["by_width"]
        self.assertEqual((b["continuous"], b["terminal"]), (2, 1))
        self.assertEqual([(p["reached"], p["accepted"]) for p in b["positions"]],
                         [(2, 2), (2, 1), (1, 1)])
        self.assertNotIn("private-id", json.dumps(report))
        self.assertNotIn("862137", json.dumps(report))

    def test_gap_forced_and_zero_width(self):
        rows = [[0, [], 0, 0, 1, 1, 0], [1, [1], 0, 0, 1, 1, 1],
                [3, [2], 1, 1, 1, 1, 1], [5, [3], 1, 1, 1, 1, 1]]
        for forced in (True, False):
            r = summarize(trace("spec-sampled", round_log=rows, rounds=4, accepted=2, think_forced=forced), 1)
            b = r["modes"]["spec-sampled"]["by_width"]
            self.assertEqual(b[0]["source"], "lookup")
            self.assertEqual(b[0]["excluded_nonterminal"], 1 + int(forced))
            self.assertEqual(b[0]["positions"][0]["reached"], int(not forced))
            self.assertEqual((b[1]["width"], b[1]["positions"]), (0, []))

    def test_missing_is_unknown_and_modes_are_separate(self):
        x = trace(rounds=4, accepted=2)
        x += trace("spec-sampled", boot="second", rounds=9, accepted=1, merged=[8, 16, 32, 0])
        x += trace("plain", boot="third", round_log=[], merged=[0, 0, 0, 0])
        x += trace(boot="fourth", phase="queue", finish="cancelled")
        x += trace(boot="fifth", finish="error")
        report = summarize(x, 5)
        self.assertEqual(report["excluded"], {"cancelled": 1, "error": 1})
        m = report["modes"]
        self.assertEqual(m["spec"]["merged_unknown_rounds"], 4)
        self.assertNotIn("merged_member_rounds", m["spec"])
        self.assertEqual(m["spec-sampled"]["merged_member_rounds"], 8)
        self.assertEqual(m["spec-sampled"]["unlogged_rounds"], 9)
        self.assertEqual(m["plain"]["merged_member_rounds"], 0)

    def test_reject_partial_duplicate_or_inconsistent_input(self):
        x = trace()
        self.assertEqual(summarize([x[1], x[0], x[2]], 1)["ends"], 1)
        for bad in (x[:-1], x + x, x[1:], x + ["{"], x + [trace(boot="orphan")[1]],
                    trace(merged=[1, 2, 3, 0]),
                    trace(rounds=True), trace(rounds=3, round_log=[]), trace("other"),
                    trace(rounds=1, round_log=[[0, [1], 1, 1, 1, 1, 0]]),
                    trace(rounds=1, round_log=[[0, [], 0, 1, 1, 1, 0]]),
                    trace(rounds=1, round_log=[[0, [], 0, 0, 1, 1, 0, 0]])):
            with self.assertRaises(ValueError):
                summarize(bad, 1)
        with self.assertRaises(ValueError):
            summarize(x, 2)

    def test_different_terminal_acceptance_can_keep_identical_rows(self):
        def report(n):
            rows = [[4, [6, 7, 8], n, 1, 0, 0, 0]]
            return summarize(trace(round_log=rows, rounds=1, accepted=n), 1)["modes"]["spec"]
        a, b = report(3), report(1)
        self.assertEqual(a["by_width"], b["by_width"])
        self.assertEqual(a["kept_drafts"], b["kept_drafts"])
        self.assertEqual((a["trimmed_drafts"], b["trimmed_drafts"]), (2, 0))
        self.assertEqual(a["by_width"][0]["continuous"], 0)

    def test_cli_failure_redacts_data_and_path(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "sensitive-log"
            f.write_text("\n".join(trace(rounds="sensitive-value")))
            p = subprocess.run([sys.executable, "-IB", str(Path(__file__).with_name("q4_round_coverage.py")),
                                str(f), "--expected-requests", "1"], capture_output=True)
        self.assertEqual((p.returncode, p.stdout), (1, b""))
        self.assertNotIn(b"sensitive", p.stderr)


if __name__ == "__main__":
    unittest.main()
