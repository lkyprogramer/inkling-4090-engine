# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
"""Entirely synthetic ABBA evidence, including independent files for each boot."""
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_experiment as gate


def write(path, obj):
    path.write_text(json.dumps(obj) + "\n", encoding="utf-8")


def build(arm, binary, **changes):
    return dict(dict(schema="astral.build.v1", engine_commit=arm.lower()*40, source_sha256=("5" if arm == "A" else "6")*64,
                     lock_sha256="9"*64, profile="release", args=["-p", "astral-cli"], rustc="rustc 1.0", nvcc=None,
                     cuda_archs="89", empty_target=True, units=3, stale_units=0, binary_sha256=gate.digest(binary)), **changes)


def sample(root, mode="replay", *, no_draft=False):
    """Build both formats on disk. Never use generated observations for a real run."""
    root.mkdir(exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("sample requires an empty directory")
    replay = mode == "replay"
    source = root / ("set.jsonl" if replay else "v1.json")
    write(source, dict(i=0, task="example", k=0, out=1, other_s=0) if replay else
          dict(suite="tb1", tasks=[dict(task="example", sha256="f"*64)]))
    inputs = dict(source_sha256=gate.digest(source), tasks_sha256="1"*64,
                  initial_state_sha256="2"*64, grader_sha256="3"*64, hardware_sha256="4"*64)
    write(root / "inputs.json", inputs)
    settings, draft = root / "settings.json", root / "draft.manifest"
    write(settings, dict(ctx=206848, tmax=4096))
    if not no_draft:
        draft.write_text("example draft\n")
    runtime = dict(startup="preset qwen4-rtx4090@1, from the environment: ASTRAL_REQUEST_LOG",
                   effective_settings_sha256=gate.digest(settings), draft_sha256=None if no_draft else gate.digest(draft))
    arms = {}
    for arm in ("A", "B"):
        binary = root / (arm + ".bin")
        binary.write_bytes(arm.encode())
        identity = dict(engine_commit=arm.lower()*40, binary_sha256=gate.digest(binary),
                        model_id="example", asset_manifest_sha256="7"*64, numerics_profile="P0",
                        tokenizer_sha256="8"*64, template_sha256=None, sampling="greedy", effort="high")
        arms[arm] = dict(identity=identity, runtime=runtime, build=build(arm, binary))
    run_ids = {block: "demo-" + block for block in gate.BLOCKS}
    plan = root / "plan.json"
    write(plan, dict(schema="astral.experiment.v2", mode=mode, difference="source", experiment_id="demo", suite="tb1",
                     run_ids=run_ids, inputs=inputs, arms=arms))
    pin = gate.freeze(plan, source)[1]
    for n, block in enumerate(gate.BLOCKS, 1):
        run_id, boot = run_ids[block], f"{n:016x}"
        base = root if replay else root / block
        base.mkdir(exist_ok=True)
        prefix = block + "." if replay else ""
        server, trace = base / (prefix + "server.log"), base / (prefix + "requests.jsonl")
        server.write_text(f"astral: {runtime['startup']}\nready in {n} ms\n")
        count = 1 if replay else n
        with trace.open("w") as f:
            for i in range(count):
                for event in ("request_queued", "request_end"):
                    print(json.dumps(dict(version=1, boot=boot, request_id=f"cmpl-{i}", event=event)), file=f)
        if replay:
            result = base / (block + ".jsonl")
            write(result, dict(i=0, task="example", status=200, out=1, want=1, s=1+n/1000, cached=0))
        else:
            key = dict(task="example", rep=1, arm="qwen", think="high")
            runs, grades = base / "runs.jsonl", base / "grades.jsonl"
            write(runs, dict(key, t0=n, t1=n+0.5, timeout=False))
            write(grades, dict(key, ok=True))
        workload = dict(suite="tb1", case_id=run_id, prompt_bytes=count, prompt_tokens=count, output_tokens=count)
        receipt = dict(schema="astral.run_receipt.v1", identity=arms[block[-1]]["identity"], workload=workload,
                       phases=[], memory=dict(ledger=[], device_peak_bytes=None, host_rss_bytes=None),
                       spec=None, quality=None)
        raw = root / (block + ".receipt.json")
        write(raw, receipt)
        gate.observe(Namespace(plan=plan, source=source, root=root, sha256=pin, block=block,
                               receipt=raw, inputs=root / "inputs.json", settings=settings,
                               binary=root / (block[-1] + ".bin"), no_draft=no_draft,
                               draft_manifest=None if no_draft else draft))
    return plan, source, root, pin


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline_cli_and_missing_observation(self):
        plan, source, root, pin = sample(self.root)
        cmd = [sys.executable, "-IB", gate.__file__]
        self.assertEqual(subprocess.check_output(cmd + ["freeze", plan, source], text=True).strip(), pin)
        cmd += ["check", plan, source, "--root", root, "--sha256", pin]
        self.assertEqual(json.loads(subprocess.check_output(cmd))["requests"], dict.fromkeys(gate.BLOCKS, 1))
        (root / "2.B.identity.json").unlink()
        failed = subprocess.run(cmd, capture_output=True)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("2.B: missing observed identity", json.loads(failed.stdout)["error"])

    def test_real_request_counts_can_change(self):
        report = gate.check(*sample(self.root, "real"))
        self.assertEqual(list(report["requests"].values()), [1, 2, 3, 4])

    def test_observe_real_files_and_refuse_overwrite(self):
        plan, source, root, pin = args = sample(self.root)
        dest = root / "1.A.identity.json"
        dest.unlink()
        cmd = [sys.executable, "-IB", gate.__file__, "observe", plan, source, "--root", root,
               "--sha256", pin, "--block", "1.A", "--receipt", root / "1.A.receipt.json",
               "--inputs", root / "inputs.json", "--settings", root / "settings.json",
               "--binary", root / "A.bin", "--draft-manifest", root / "draft.manifest"]
        receipt = json.loads((root / "1.A.receipt.json").read_bytes())
        receipt["workload"]["prompt"] = "private fixture"
        for name, replacement, expected in (("A.bin", b"wrong binary", "binary_sha256"),
                                            ("settings.json", b'{"ctx":1}', "effective_settings_sha256"),
                                            ("draft.manifest", b"old draft", "draft_sha256"),
                                            ("1.A.receipt.json", json.dumps(receipt).encode(), "workload fields"),
                                            ("inputs.json", b"", "missing or empty inputs")):
            with self.subTest(name=name):
                path = root / name
                previous = path.read_bytes()
                path.write_bytes(replacement)
                failed = subprocess.run(cmd, capture_output=True)
                self.assertEqual(failed.returncode, 1)
                self.assertIn(expected, json.loads(failed.stdout)["error"])
                self.assertNotIn(b"private fixture", failed.stdout + failed.stderr)
                self.assertFalse(dest.exists())
                path.write_bytes(previous)
        self.assertEqual(json.loads(subprocess.check_output(cmd))["status"], "RECORDED")
        self.assertEqual(gate.check(*args)["status"], "PASS")
        original = dest.read_bytes()
        failed = subprocess.run(cmd, capture_output=True)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("already exists", json.loads(failed.stdout)["error"])
        self.assertEqual(dest.read_bytes(), original)

    def test_explicit_no_draft(self):
        args = sample(self.root, no_draft=True)
        self.assertEqual(gate.check(*args)["status"], "PASS")
        self.assertIsNone(json.loads((self.root / "1.A.identity.json").read_bytes())["runtime"]["draft_sha256"])

    def test_wrong_identity_is_rejected_by_field(self):
        args = sample(self.root)
        path = self.root / "3.B.identity.json"
        original = path.read_bytes()
        for field in ("runtime.draft_sha256", "runtime.effective_settings_sha256",
                      "inputs.grader_sha256", "inputs.initial_state_sha256", "inputs.tasks_sha256",
                      "receipt.identity.engine_commit", "receipt.identity.binary_sha256",
                      "receipt.identity.asset_manifest_sha256", "receipt.identity.sampling"):
            with self.subTest(field=field):
                run = json.loads(original)
                parts = field.split(".")
                obj = run
                for part in parts[:-1]:
                    obj = obj[part]
                obj[parts[-1]] = "c"*64
                write(path, run)
                with self.assertRaisesRegex(gate.Invalid, "3.B: .*" + parts[-1]):
                    gate.check(*args)

    def test_reused_run_or_resigned_copy_of_log(self):
        for key in ("run_id", "boot", "jsonl", "requests.jsonl"):
            with self.subTest(key=key):
                root = self.root / key
                args = sample(root)
                path = root / "4.A.identity.json"
                run = json.loads(path.read_bytes())
                if key in ("run_id", "boot"):
                    run[key] = json.loads((root / "1.A.identity.json").read_bytes())[key]
                else:
                    copied = root / ("4.A." + key)
                    copied.write_bytes((root / ("1.A." + key)).read_bytes())
                    run["sha256"][copied.name] = gate.digest(copied)
                write(path, run)
                with self.assertRaisesRegex(gate.Invalid, "4.A: (wrong block|.*reused)"):
                    gate.check(*args)

    def test_mixed_boot_or_wrong_count_with_updated_log_digest(self):
        for mode in ("foreign", "extra"):
            with self.subTest(mode=mode):
                root = self.root / mode
                args = sample(root)
                path = root / "1.A.identity.json"
                run = json.loads(path.read_bytes())
                trace = root / "1.A.requests.jsonl"
                extra = (root / "2.B.requests.jsonl").read_text()
                if mode == "extra":
                    extra = extra.replace("0000000000000002", run["boot"]).replace("cmpl-0", "cmpl-1")
                trace.write_text(trace.read_text() + extra)
                run["sha256"][trace.name] = gate.digest(trace)
                write(path, run)
                with self.assertRaisesRegex(gate.Invalid, "mixed boot|wrong replay request count"):
                    gate.check(*args)

    def test_pin_source_and_startup_line_are_independent(self):
        plan, source, root, pin = args = sample(self.root / "plan")
        plan.write_text(plan.read_text() + "\n")
        with self.assertRaisesRegex(gate.Invalid, "plan changed"):
            gate.check(*args)
        plan, source, root, pin = args = sample(self.root / "source")
        source.write_text(source.read_text() + "\n")
        with self.assertRaisesRegex(gate.Invalid, "source digest mismatch"):
            gate.check(*args)
        plan, source, root, pin = args = sample(self.root / "startup")
        path = root / "1.A.identity.json"
        run = json.loads(path.read_bytes())
        server = root / "1.A.server.log"
        server.write_text("astral: preset qwen4-rtx4090@1\n")
        run["sha256"][server.name] = gate.digest(server)
        write(path, run)
        with self.assertRaisesRegex(gate.Invalid, "startup settings mismatch"):
            gate.check(*args)

    def variant(self, change):
        """The sample's plan after `change`, frozen again."""
        with tempfile.TemporaryDirectory() as tmp:
            plan, source, _, _ = sample(Path(tmp))
            p = json.loads(plan.read_bytes())
            change(p, p["arms"]["A"], p["arms"]["B"])
            write(plan, p)
            return gate.freeze(plan, source)[0]

    def same_binary(self, p, a, b, kind):
        p["difference"] = kind
        for field in ("binary_sha256", "engine_commit"):
            b["identity"][field] = a["identity"][field]
        b["build"] = a["build"]

    def test_declared_difference_holds(self):
        self.variant(lambda p, a, b: None)
        self.variant(lambda p, a, b: self.same_binary(p, a, b, "none"))

        def switch(p, a, b):
            self.same_binary(p, a, b, "settings")
            b["runtime"] = dict(b["runtime"], effective_settings_sha256="e"*64)
        self.variant(switch)

        def deployed(p, a, b):
            a["build"] = None
        self.assertIn("A: build of the binary", gate.validate_difference(self.variant(deployed)))

    def test_candidate_that_was_never_built_is_refused(self):
        def stale(p, a, b):
            # The ABBA of 2026-12-27: other sources, a successful build of 0.1 s, the old binary.
            b["identity"]["binary_sha256"] = b["build"]["binary_sha256"] = a["identity"]["binary_sha256"]
            b["build"].update(stale_units=3)

        def hidden(p, a, b):
            b["identity"]["binary_sha256"] = b["build"]["binary_sha256"] = a["identity"]["binary_sha256"]
        cases = {
            "B: build reused": stale,
            "same binary: the candidate was not run": hidden,
            "B: build reused an": lambda p, a, b: b["build"].update(empty_target=False),
            "B: no build record": lambda p, a, b: b.update(build=None),
            "B: binary is not the one": lambda p, a, b: b["build"].update(binary_sha256="d"*64),
            "B: build of another commit": lambda p, a, b: b["build"].update(engine_commit="d"*40),
            "built from the same source": lambda p, a, b: b["build"].update(source_sha256=a["build"]["source_sha256"]),
            "another lock_sha256": lambda p, a, b: b["build"].update(lock_sha256="d"*64),
            "another rustc": lambda p, a, b: b["build"].update(rustc="rustc 2.0"),
            "differ in settings too": lambda p, a, b: b.update(runtime=dict(b["runtime"], effective_settings_sha256="e"*64)),
            "sampling missing or mismatched": lambda p, a, b: b["identity"].update(sampling="top_p"),
            "are different binaries": lambda p, a, b: p.update(difference="none"),
            "with the same settings": lambda p, a, b: self.same_binary(p, a, b, "settings"),
            "invalid difference": lambda p, a, b: p.update(difference="binary"),
            "invalid plan": lambda p, a, b: p.update(schema="astral.experiment.v1"),
        }
        for error, change in cases.items():
            with self.subTest(error=error), self.assertRaisesRegex(gate.Invalid, error):
                self.variant(change)

    def test_binary_replaced_after_freeze(self):
        plan, source, root, pin = sample(self.root)
        (root / "2.B.identity.json").unlink()
        (root / "B.bin").write_bytes(b"A")
        with self.assertRaisesRegex(gate.Invalid, "receipt binary_sha256 mismatch"):
            gate.observe(Namespace(plan=plan, source=source, root=root, sha256=pin, block="2.B",
                                   receipt=root / "2.B.receipt.json", inputs=root / "inputs.json",
                                   settings=root / "settings.json", binary=root / "B.bin", no_draft=False,
                                   draft_manifest=root / "draft.manifest"))

    def test_settings_preview_is_not_a_run(self):
        args = sample(self.root)
        (self.root / "2.B.requests.jsonl").write_text("")
        with self.assertRaisesRegex(gate.Invalid, "2.B: empty or incomplete request log"):
            gate.check(*args)


if __name__ == "__main__":
    unittest.main()
