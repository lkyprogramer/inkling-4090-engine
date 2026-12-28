# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
"""A stand-in for cargo that keeps an old executable when the target already holds one, as cargo does with stale mtimes."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_build as rb

CARGO = """#!/bin/sh
exe=$CARGO_TARGET_DIR/release/astral
fresh=true
[ -e "$exe" ] || { mkdir -p "$CARGO_TARGET_DIR/release"; cat src.rs > "$exe"; fresh=false; }
[ -z "$FAKE_TOUCH" ] || echo x >> src.rs
echo "{\\"reason\\":\\"compiler-artifact\\",\\"target\\":{\\"name\\":\\"astral\\"},\\"fresh\\":$fresh,\\"executable\\":\\"$exe\\"}"
echo "{\\"reason\\":\\"build-finished\\",\\"success\\":${FAKE_OK:-true}}"
"""


class RecordBuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        self.src.mkdir()
        (self.src / "Cargo.lock").write_text("lock")
        (self.src / "src.rs").write_text("D")
        self.cargo = self.root / "cargo"
        self.cargo.write_text(CARGO)
        self.cargo.chmod(0o755)
        for patch in (mock.patch.object(rb, "tool", lambda cmd: "v1"), mock.patch.dict(os.environ, clear=False)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("NVCC", None)

    def build(self, target):
        return rb.record(self.src, self.root / target, "a"*40, cargo=str(self.cargo))[1]

    def test_two_sources_give_two_records(self):
        d = self.build("d")
        (self.src / "src.rs").write_text("E")
        e = self.build("e")
        self.assertNotEqual(d["binary_sha256"], e["binary_sha256"])
        self.assertNotEqual(d["source_sha256"], e["source_sha256"])
        self.assertEqual((e["stale_units"], e["units"], e["empty_target"]), (0, 1, True))
        self.assertNotIn(str(self.root), json.dumps(e))

    def test_used_target_is_refused(self):
        self.build("d")
        (self.src / "src.rs").write_text("E")
        with self.assertRaisesRegex(rb.Refused, "not empty"):
            self.build("d")

    def test_source_that_moves_or_build_that_fails(self):
        os.environ["FAKE_TOUCH"] = "1"
        with self.assertRaisesRegex(rb.Refused, "changed during"):
            self.build("d")
        del os.environ["FAKE_TOUCH"]
        os.environ["FAKE_OK"] = "false"
        with self.assertRaisesRegex(rb.Refused, "did not report"):
            self.build("e")

    def test_reused_units_are_counted(self):
        unit = dict(reason="compiler-artifact", target=dict(name="astral"), executable="/t/astral")
        lines = [json.dumps(dict(unit, fresh=f)) for f in (True, False)] + ['{"reason":"build-finished","success":true}', "warning"]
        self.assertEqual(rb.built(lines, "astral")[1:], (2, 1))

    def test_untracked_and_renamed_files_change_the_digest(self):
        seen = {rb.tree_sha(self.src)}
        (self.src / "new.rs").write_text("x")
        seen.add(rb.tree_sha(self.src))
        (self.src / "new.rs").rename(self.src / "other.rs")
        seen.add(rb.tree_sha(self.src))
        (self.src / "target").mkdir()
        (self.src / "target" / "junk").write_text("x")
        seen.add(rb.tree_sha(self.src))
        self.assertEqual(len(seen), 3)


if __name__ == "__main__":
    unittest.main()
