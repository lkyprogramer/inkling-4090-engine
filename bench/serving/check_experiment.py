# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
"""Pin a taskbench ABBA plan, package each observation and check the four runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re


BLOCKS = ("1.A", "2.B", "3.B", "4.A")
INPUTS = ("source_sha256", "tasks_sha256", "initial_state_sha256", "grader_sha256", "hardware_sha256")
DIFFERENCES = ("source", "settings", "none")
BUILD = ("schema", "engine_commit", "source_sha256", "lock_sha256", "profile", "args", "rustc", "nvcc", "cuda_archs",
         "empty_target", "units", "stale_units", "binary_sha256")
TOOLCHAIN = ("lock_sha256", "profile", "args", "rustc", "nvcc", "cuda_archs")


class Invalid(ValueError):
    """Only fixed labels reach the report. Source data can contain private tasks."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def unique_keys(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def parse(data):
    value = json.loads(data, object_pairs_hook=unique_keys)
    require(isinstance(value, dict), "expected JSON object")
    return value


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nonempty(value):
    return isinstance(value, str) and value.strip()


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def match(actual, expected, name):
    require(isinstance(actual, dict), f"missing {name}")
    for field, value in expected.items():
        require(field in actual and actual[field] == value, f"{name}.{field} missing or mismatched")
    require(actual.keys() == expected.keys(), f"unexpected {name} field")


def validate_arm(arm):
    identity = arm["identity"]
    text = ("model_id", "numerics_profile", "sampling")
    hashes = ("binary_sha256", "asset_manifest_sha256", "tokenizer_sha256")
    require(set(identity) == {*text, *hashes, "engine_commit", "template_sha256", "effort"},
            "invalid RunReceipt v1 identity fields")
    require(re.fullmatch("[0-9a-f]{7,40}", identity["engine_commit"]), "invalid engine_commit")
    for field in text:
        require(nonempty(identity[field]), f"invalid {field}")
    for field in hashes:
        require(sha(identity[field]), f"invalid {field}")
    require(identity["template_sha256"] is None or sha(identity["template_sha256"]), "invalid template_sha256")
    require(identity["effort"] is None or nonempty(identity["effort"]), "invalid effort")
    runtime = arm["runtime"]
    require(set(runtime) == {"startup", "effective_settings_sha256", "draft_sha256"}, "invalid runtime fields")
    require(re.fullmatch(r"preset \S+@\d+(?:, from the environment: .+)?|no preset, \d+ settings from the environment",
                         runtime["startup"]), "invalid startup settings")
    require(sha(runtime["effective_settings_sha256"]), "invalid effective_settings_sha256")
    require(runtime["draft_sha256"] is None or sha(runtime["draft_sha256"]), "invalid draft_sha256")


def validate_build(name, arm):
    """The record of record_build.py. None: an existing binary, known by its digest only."""
    build = arm["build"]
    if build is None:
        return
    require(set(build) == set(BUILD) and build["schema"] == "astral.build.v1", f"{name}: invalid build record")
    for field in ("source_sha256", "lock_sha256", "binary_sha256"):
        require(sha(build[field]), f"{name}: invalid build {field}")
    require(build["empty_target"] is True and type(build["units"]) is int and build["units"] > 0
            and type(build["stale_units"]) is int and build["stale_units"] == 0,
            f"{name}: build reused an earlier target")
    require(build["binary_sha256"] == arm["identity"]["binary_sha256"], f"{name}: binary is not the one that was built")
    require(build["engine_commit"] == arm["identity"]["engine_commit"], f"{name}: build of another commit")


def validate_difference(plan):
    """What the plan says differs between A and B must differ, and nothing it does not name."""
    kind, (a, b) = plan["difference"], (plan["arms"][x] for x in "AB")
    require(kind in DIFFERENCES, "invalid difference")
    for name, arm in zip("AB", (a, b)):
        validate_build(name, arm)
    same_binary = a["identity"]["binary_sha256"] == b["identity"]["binary_sha256"]
    same_runtime = a["runtime"] == b["runtime"]
    if kind == "source":
        require(not same_binary, "A and B are the same binary: the candidate was not run")
        require(b["build"], "B: no build record, the candidate cannot be shown to have run")
        require(same_runtime, "A and B differ in settings too")
        if a["build"]:
            require(a["build"]["source_sha256"] != b["build"]["source_sha256"], "A and B were built from the same source")
            for field in TOOLCHAIN:
                require(a["build"][field] == b["build"][field], f"A and B were built with another {field}")
    else:
        require(same_binary, "A and B are different binaries")
        require(same_runtime == (kind == "none"), "A and B run with the same settings" if same_runtime
                else "A and B differ in settings")
    shared = {k: v for k, v in a["identity"].items() if k not in ("binary_sha256", "engine_commit")}
    match({k: v for k, v in b["identity"].items() if k in shared}, shared, "B against A")
    unproven = ["running process image", "kernels and paths taken"]
    return unproven + [f"{x}: build of the binary" for x, arm in zip("AB", (a, b)) if arm["build"] is None]


def freeze(plan_path, source):
    data = plan_path.read_bytes()
    plan = parse(data)
    require(plan["schema"] == "astral.experiment.v2" and plan["mode"] in ("replay", "real"), "invalid plan")
    require(nonempty(plan["suite"]) and nonempty(plan["experiment_id"]), "missing suite or experiment_id")
    runs = plan["run_ids"]
    require(set(runs) == set(BLOCKS) and all(map(nonempty, runs.values())) and len(set(runs.values())) == 4,
            "expected four distinct ABBA run IDs")
    require(set(plan["arms"]) == {"A", "B"}, "expected A and B")
    for arm in plan["arms"].values():
        validate_arm(arm)
    validate_difference(plan)
    inputs = plan["inputs"]
    require(set(inputs) == set(INPUTS) and all(map(sha, inputs.values())), "invalid input digests")
    require(digest(source) == inputs["source_sha256"], "source digest mismatch")
    if plan["mode"] == "replay":
        with source.open("rb") as f:
            count = sum(1 for _ in f)
        require(count, "empty replay source")
    else:
        require(parse(source.read_bytes())["suite"] == plan["suite"], "suite mismatch")
        count = None
    return plan, hashlib.sha256(data).hexdigest(), count


def read_trace(path):
    queued, ended, seen = set(), set(), set()
    boot = None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            row = parse(line)
            if boot is None:
                boot = row["boot"]
                require(re.fullmatch("[0-9a-f]{16}", boot), "invalid boot")
            require(type(row["version"]) is int and row["version"] == 1 and row["boot"] == boot,
                    "mixed boot or unknown request log version")
            rid, event = row["request_id"], row["event"]
            require(nonempty(rid) and nonempty(event), "missing request ID or event")
            seen.add(rid)
            if event == "request_queued":
                require(rid not in queued, "duplicate request")
                queued.add(rid)
            elif event == "request_end":
                require(rid in queued and rid not in ended, "unmatched request end")
                ended.add(rid)
    require(queued and queued == ended == seen, "empty or incomplete request log")
    return boot, len(ended), h.hexdigest()


def validate_run(plan, pin, block, run):
    require(run["schema"] == "astral.experiment_run.v1" and run["experiment_sha256"] == pin,
            "observation from another plan")
    require(run["block"] == block and run["run_id"] == plan["run_ids"][block], "wrong block or run ID")
    arm = plan["arms"][block[-1]]
    match(run.get("inputs"), plan["inputs"], "inputs")
    match(run.get("runtime"), arm["runtime"], "runtime")
    receipt = run.get("receipt")
    require(isinstance(receipt, dict) and receipt.get("schema") == "astral.run_receipt.v1", "missing RunReceipt v1")
    match(receipt.get("identity"), arm["identity"], "identity")
    workload = receipt["workload"]
    require(set(workload) == {"suite", "case_id", "prompt_bytes", "prompt_tokens", "output_tokens"},
            "invalid RunReceipt v1 workload fields")
    require(workload["suite"] == plan["suite"] and workload["case_id"] == run["run_id"], "wrong receipt workload")
    for key in ("prompt_bytes", "prompt_tokens", "output_tokens"):
        require(type(workload[key]) is int and 0 <= workload[key] < 2**64, "invalid receipt workload")


def layout(plan, root, block):
    if plan["mode"] == "replay":
        return root, block + "."
    return root / block, ""


def read_logs(base, prefix, expected, seen):
    server, events = prefix + "server.log", prefix + "requests.jsonl"
    results = prefix + "jsonl" if prefix else "runs.jsonl"
    hashes = {}
    for name in [server, results] + ([] if prefix else ["grades.jsonl"]):
        path = base / name
        require(path.is_file() and path.stat().st_size, f"missing or empty {name}")
        hashes[name] = digest(path)
    require((base / events).is_file(), "missing request log")
    boot, count, hashes[events] = read_trace(base / events)
    require(expected is None or count == expected, "wrong replay request count")
    for name in (events, results):
        require(hashes[name] not in seen, f"reused {name}")
        seen.add(hashes[name])
    with (base / server).open(encoding="utf-8") as f:
        lines = [s.rstrip("\r\n") for s in f if s.startswith(("astral: preset ", "astral: no preset,"))]
    require(len(lines) == 1, "missing or ambiguous startup settings")
    return lines[0][len("astral: "):], boot, hashes, count


def observe(args):
    """Package independent measurements. The plan only supplies constraints and layout."""
    plan, pin, expected = freeze(args.plan, args.source)
    require(args.sha256 == pin, "plan changed after freeze")
    base, prefix = layout(plan, args.root, args.block)
    sidecar = base / (prefix + "identity.json")
    require(not sidecar.exists(), "observation already exists")
    for key in ("receipt", "inputs", "settings", "binary", "draft_manifest"):
        path = getattr(args, key)
        if key == "draft_manifest" and args.no_draft:
            continue
        require(path.is_file() and path.stat().st_size, f"missing or empty {key}")

    receipt = parse(args.receipt.read_bytes())
    require(receipt.get("schema") == "astral.run_receipt.v1", "missing RunReceipt v1")
    require(receipt["identity"]["binary_sha256"] == digest(args.binary), "receipt binary_sha256 mismatch")
    require(receipt.keys() <= {"schema", "identity", "workload", "phases", "memory", "spec", "quality"},
            "unexpected receipt fields")
    inputs = parse(args.inputs.read_bytes())
    settings = args.settings.read_bytes()
    require(parse(settings), "missing effective settings")
    startup, boot, hashes, count = read_logs(base, prefix, expected, set())
    runtime = dict(startup=startup, effective_settings_sha256=hashlib.sha256(settings).hexdigest(),
                   draft_sha256=None if args.no_draft else digest(args.draft_manifest))
    run = dict(schema="astral.experiment_run.v1", experiment_sha256=pin, block=args.block,
               run_id=receipt["workload"]["case_id"], boot=boot, receipt=receipt,
               runtime=runtime, inputs=inputs, sha256=hashes)
    validate_run(plan, pin, args.block, run)
    data = json.dumps(run, allow_nan=False)
    with sidecar.open("x", encoding="utf-8") as f:
        f.write(data + "\n")
    return {"status": "RECORDED", "block": args.block, "requests": count}


def check(plan_path, source, root, pin):
    plan, fingerprint, expected = freeze(plan_path, source)
    require(pin == fingerprint, "plan changed after freeze")
    seen, counts = set(), {}
    for block in BLOCKS:
        try:
            base, prefix = layout(plan, root, block)
            sidecar = base / (prefix + "identity.json")
            require(sidecar.is_file(), "missing observed identity")
            run = parse(sidecar.read_bytes())
            validate_run(plan, pin, block, run)
            require(run["boot"] not in seen, "reused boot")
            seen.add(run["boot"])
            startup, boot, hashes, counts[block] = read_logs(base, prefix, expected, seen)
            require(boot == run["boot"], "request log boot mismatch")
            require(startup == run["runtime"]["startup"], "startup settings mismatch")
            match(run.get("sha256"), hashes, "sha256")
        except Invalid as error:
            raise Invalid(f"{block}: {error}") from error
    return {"status": "PASS", "experiment_sha256": pin, "requests": counts, "difference": plan["difference"],
            "unproven": validate_difference(plan)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("freeze", "check", "observe"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("plan", type=Path)
        cmd.add_argument("source", type=Path)
        if mode != "freeze":
            cmd.add_argument("--root", type=Path, required=True)
            cmd.add_argument("--sha256", required=True)
        if mode == "observe":
            cmd.add_argument("--block", choices=BLOCKS, required=True)
            for field in ("receipt", "inputs", "settings", "binary"):
                cmd.add_argument("--" + field, type=Path, required=True)
            draft = cmd.add_mutually_exclusive_group(required=True)
            draft.add_argument("--draft-manifest", type=Path)
            draft.add_argument("--no-draft", action="store_true")
    args = parser.parse_args()
    try:
        if args.mode == "freeze":
            print(freeze(args.plan, args.source)[1])
            return 0
        if args.mode == "observe":
            print(json.dumps(observe(args)))
            return 0
        report = check(args.plan, args.source, args.root, args.sha256)
    except Invalid as error:
        report = {"status": "FAIL", "error": str(error)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        report = {"status": "FAIL", "error": "invalid or incomplete experiment evidence"}
    print(json.dumps(report))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
