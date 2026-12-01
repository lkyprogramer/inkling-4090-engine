# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 inkling-4090-engine contributors
import json
from pathlib import Path
import tempfile
import unittest

from teacher_forced_verdicts import judge


class TeacherForcedTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.manifest = {
            "version": 1, "budget": 2, "eos_policy": "ignore", "eos_ids": [],
            "cases": [{"i": 0, "ids": [30, 31]}],
        }
        self.reference = [{"i": 0, "plen": 2, "gen": [8, 9], "ref_top1": [8, 7], "ref_margin": [0.2, 0.3]}]
        self.tokens = [30, 31, 8, 9]
        self.score = [
            "pos 0  next 31  want 31      margin 1.4  logit[want] -4.0",
            "pos 1  next 8  want 8      margin 0.200  logit[want] 4.0",
            "pos 2  next 7  want 9  XX  margin 0.300  logit[want] 3.0",
            "agreement 2/3",
        ]
        self.cmp = [
            "4 tokens: max |logit diff| 0.0100; argmax step (7, 4.2) prefill (7, 4.201)",
            "near-top max |diff| 0.01 at 7 (step 4.200 prefill 4.201); largest at 7 (step 4.200 prefill 4.201); KL(step||prefill) -2.43e-16",
        ]

    def run_judge(self, **options):
        manifest_path = self.directory / "manifest.json"
        manifest_path.write_text(json.dumps(self.manifest))
        (self.directory / "ref.json").write_text(json.dumps(self.reference))
        (self.directory / "00.ids").write_text(" ".join(map(str, self.tokens)))
        (self.directory / "score_00.txt").write_text("\n".join(self.score))
        (self.directory / "cmp_00.txt").write_text("\n".join(self.cmp))
        return judge(self.directory, manifest_path, **options)

    def test_full_budget_preserves_near_ties(self):
        out = self.run_judge()
        self.assertTrue(out["pass"], out)
        self.assertEqual(out["rows"][0]["generated_range"], [1, 2])

    def test_v7_failure_only_when_required(self):
        self.cmp[0] = self.cmp[0].replace("prefill (7,", "prefill (8,")
        self.assertFalse(self.run_judge()["pass"])
        self.assertTrue(self.run_judge(v56_only=True)["pass"])

    def test_empty_or_short_continuation_with_ignore_eos(self):
        for n in (0, 1):
            with self.subTest(tokens=n):
                for key in ("gen", "ref_top1", "ref_margin"):
                    self.reference[0][key] = self.reference[0][key][:n]
                self.assertFalse(self.run_judge()["pass"])

    def test_terminal_eos_can_shorten_continuation(self):
        self.manifest.update(eos_policy="stop", eos_ids=[8])
        self.reference[0].update(gen=[8], ref_top1=[8], ref_margin=[0.2], stop_type="eos")
        self.tokens.pop()
        self.score = self.score[:2] + ["agreement 2/2"]
        self.cmp[0] = self.cmp[0].replace("4 tokens", "3 tokens")
        self.assertTrue(self.run_judge()["pass"])
        self.manifest["eos_ids"] = [9]
        self.assertFalse(self.run_judge()["pass"])

    def test_missing_duplicate_and_wrong_reference_case(self):
        original = self.reference
        for refs in ([], original * 2, [dict(original[0], i=1)]):
            with self.subTest(reference=refs):
                self.reference = refs
                self.assertFalse(self.run_judge()["pass"])

    def test_wrong_frozen_prompt(self):
        self.manifest["cases"][0]["ids"][0] = 99
        self.assertFalse(self.run_judge()["pass"])

    def test_missing_duplicate_and_invalid_score_position(self):
        original = self.score
        for rows in (original[1:], original + original[1:2],
                     [original[0], original[1].replace("pos 1", "pos 8")] + original[2:],
                     [original[0], original[1].replace("want 8", "want 2")] + original[2:]):
            with self.subTest(score=rows):
                self.score = rows
                self.assertFalse(self.run_judge()["pass"])

    def test_nonfinite_and_missing_diagnostics_fail_even_in_v56_only_mode(self):
        original = self.cmp
        for cmp in (original[:1], original * 2, [original[0], original[1].replace("-2.43e-16", "NaN")],
                    [original[0].replace("4.2)", "Inf)"), original[1]]):
            with self.subTest(cmp=cmp):
                self.cmp = cmp
                self.assertFalse(self.run_judge(v56_only=True)["pass"])

    def test_nonfinite_scores_and_reference_margins(self):
        self.score[0] = self.score[0].replace("1.4", "1e999")
        self.assertFalse(self.run_judge()["pass"])
        self.score[0] = self.score[0].replace("1e999", "1.4")
        self.reference[0]["ref_margin"] = [0.2, float("nan")]
        self.assertFalse(self.run_judge()["pass"])


if __name__ == "__main__":
    unittest.main()
