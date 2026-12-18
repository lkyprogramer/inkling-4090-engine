# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FORMATTED = "fn main() {}\n"
UNFORMATTED = "fn main( )  { }\n"


class PreCommitRustfmtTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="astral hook ")
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.git("init", "-q")
        self.git("config", "user.name", "Format test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.hooksPath", ".githooks")
        hooks = self.repo / ".githooks"
        hooks.mkdir()
        hook = ROOT / ".githooks" / "pre-commit"
        if hook.exists():
            shutil.copy2(hook, hooks / "pre-commit")
        shutil.copy2(ROOT / "rust-toolchain.toml", self.repo / "rust-toolchain.toml")
        (self.repo / "Cargo.toml").write_text(
            '[package]\nname = "format-fixture"\nversion = "0.1.0"\nedition = "2024"\n'
        )
        (self.repo / "src").mkdir()
        self.source = self.repo / "src" / "main.rs"
        self.source.write_text(FORMATTED)
        self.git("add", "Cargo.toml", "rust-toolchain.toml", "src/main.rs")
        self.git("-c", "core.hooksPath=/dev/null", "commit", "-qm", "fixture")

    def git(self, *args, check=True):
        return subprocess.run(
            ["git", *args], cwd=self.repo, env=self.env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=check, timeout=60,
        )

    def test_blocks_unformatted_staged_source_even_if_worktree_is_formatted(self):
        before = self.git("rev-parse", "HEAD").stdout
        self.source.write_text(UNFORMATTED)
        self.git("add", "src/main.rs")
        self.source.write_text(FORMATTED)
        result = self.git("commit", "-qm", "bad staged source", check=False)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("Diff in", result.stdout)
        self.assertEqual(self.git("rev-parse", "HEAD").stdout, before)
        self.assertEqual(self.git("show", ":src/main.rs").stdout, UNFORMATTED)
        self.assertEqual(self.source.read_text(), FORMATTED)

    def test_commits_formatted_index_without_modifying_unstaged_source(self):
        formatted = "fn main() {}\n\nfn helper() {}\n"
        self.source.write_text(formatted)
        self.git("add", "src/main.rs")
        self.source.write_text(UNFORMATTED)
        result = self.git("commit", "-qm", "good staged source", check=False)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.git("show", "HEAD:src/main.rs").stdout, formatted)
        self.assertEqual(self.source.read_text(), UNFORMATTED)

    def test_documentation_only_commit_does_not_need_cargo(self):
        (self.repo / "README.md").write_text("Docs only.\n")
        self.git("add", "README.md")
        # Even if cargo is present on PATH, fail the test if the hook calls it.
        bin_dir = self.repo / "bin"
        bin_dir.mkdir()
        cargo = bin_dir / "cargo"
        cargo.write_text("#!/bin/sh\nexit 21\n")
        cargo.chmod(0o755)
        self.env["PATH"] = f"{bin_dir}{os.pathsep}{self.env['PATH']}"
        result = self.git("commit", "-qm", "docs only", check=False)
        self.assertEqual(result.returncode, 0, result.stdout)
