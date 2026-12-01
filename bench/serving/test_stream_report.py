# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPORT = Path(__file__).resolve().parents[1] / "llamacpp_compare" / "stream_report.py"
ROW = dict(set="a", case=1, rep=0, prompt_sha256="1" * 64, prompt_tokens=20, n=5,
           finish_reason="length", ttft_ms=10, last_content_ms=30, eof_ms=100,
           chunks=2, itl_ms=[20], decode_ms_per_tok=5, decode_tps=200)


class StreamReportTest(unittest.TestCase):
    def run_report(self, baseline, candidate):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for label, rows in (("llama-ar", baseline), ("astral-ar", candidate)):
                (output / f"{label}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            process = subprocess.run([sys.executable, "-B", str(REPORT), directory], capture_output=True, text=True)
            return process, (output / "pair_llama-ar__astral-ar.csv").exists()

    def test_matching_arms_can_be_paired(self):
        process, pair_written = self.run_report([ROW], [ROW])
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertTrue(pair_written)

    def test_unmatched_and_duplicate_data_do_not_publish_pairs(self):
        variants = [[dict(ROW, prompt_sha256="2" * 64)], [dict(ROW, n=9, decode_ms_per_tok=2.5, decode_tps=400)],
                    [ROW, ROW], [dict(ROW, rep=1)], [dict(ROW, case=2)], []]
        for rows in variants:
            with self.subTest(rows=rows):
                process, pair_written = self.run_report([ROW], rows)
                self.assertNotEqual(process.returncode, 0, process.stdout)
                self.assertFalse(pair_written)
