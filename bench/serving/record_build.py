# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
"""Run one release build into an empty target directory and record what went in and what came out."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SKIP = {".git", "target"}


class Refused(ValueError):
    pass


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha(root):
    """Every file below `root` but .git and target, tracked or not: names, link targets and contents."""
    h = hashlib.sha256()
    for path, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP)
        for name in sorted(files + [d for d in dirs if os.path.islink(os.path.join(path, d))]):
            if path == str(root) and name in SKIP:
                continue
            p = Path(path, name)
            body = "link " + os.readlink(p) if p.is_symlink() else file_sha(p)
            h.update(json.dumps([p.relative_to(root).as_posix(), body]).encode() + b"\n")
    return h.hexdigest()


def built(lines, name):
    """The executable `name` that this cargo run reports, and how many units it took from an earlier build."""
    exe, units, stale, done = None, 0, 0, False
    for line in lines:
        if not line.startswith("{"):
            continue
        m = json.loads(line)
        if m.get("reason") == "compiler-artifact":
            units += 1
            stale += bool(m["fresh"])
            if m["target"]["name"] == name and m.get("executable"):
                exe = Path(m["executable"])
        elif m.get("reason") == "build-finished":
            done = m["success"]
    if not done or exe is None:
        raise Refused("cargo did not report a finished build of the executable")
    return exe, units, stale


def tool(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def record(src, target, commit, name="astral", args=("-p", "astral-cli"), cargo="cargo"):
    src, target = src.resolve(), target.resolve()
    if target.exists() and any(target.iterdir()):
        raise Refused("the target directory is not empty")
    lock = src / "Cargo.lock"
    if not lock.is_file():
        raise Refused("no Cargo.lock")
    before = tree_sha(src), file_sha(lock)
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    cmd = [cargo, "build", "--release", "--locked", "--offline", "--message-format=json-render-diagnostics", *args]
    out = subprocess.run(cmd, cwd=src, env=env, stdout=subprocess.PIPE, text=True)
    if out.returncode:
        raise Refused("the build failed")
    exe, units, stale = built(out.stdout.splitlines(), name)
    if not exe.resolve().is_relative_to(target):
        raise Refused("the executable is outside the target directory")
    if (tree_sha(src), file_sha(lock)) != before:
        raise Refused("the source changed during the build")
    nvcc = os.environ.get("NVCC")
    return exe, dict(schema="astral.build.v1", engine_commit=commit, source_sha256=before[0], lock_sha256=before[1],
                     profile="release", args=list(args), rustc=tool(["rustc", "--version"]),
                     nvcc=tool([nvcc, "--version"]).splitlines()[-1] if nvcc else None,
                     cuda_archs=os.environ.get("ASTRAL_CUDA_ARCHS"), empty_target=True, units=units, stale_units=stale,
                     binary_sha256=file_sha(exe))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--target", type=Path, required=True, help="missing or empty")
    p.add_argument("--commit", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bin", default="astral")
    p.add_argument("args", nargs="*", default=["-p", "astral-cli"], help="cargo arguments after --")
    a = p.parse_args()
    try:
        with a.out.open("x", encoding="utf-8") as f:
            try:
                exe, rec = record(a.source, a.target, a.commit, a.bin, tuple(a.args))
            except BaseException:
                a.out.unlink()
                raise
            f.write(json.dumps(rec, indent=1) + "\n")
    except (Refused, OSError, subprocess.CalledProcessError) as e:
        print("record_build: " + (str(e) if isinstance(e, Refused) else type(e).__name__), file=sys.stderr)
        return 1
    print(rec["binary_sha256"], exe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
