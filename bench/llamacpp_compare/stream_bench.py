# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 inkling-4090-engine contributors
"""Single-stream serving benchmark for Astral and llama-server.

Sends chat-template token ids to streaming /v1/completions. Measures first and
last content delivery, response EOF, inter-chunk intervals, and decode tok/s
using validated usage. Runs one unrecorded warm-up.

    python3 stream_bench.py <base url> ids.json <label> <reps> out.jsonl ['{"speculative": false}']
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "serving"), str(here)]
from completion_stream import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("ids_file", type=Path)
    parser.add_argument("label")
    parser.add_argument("reps", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("extra", nargs="?", type=json.loads, default={})
    args = parser.parse_args()
    fixed = {
        "ignore_eos": True, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
    }
    reserved = {"prompt", "max_completion_tokens", "n", "best_of", "stop", "echo"}
    if not isinstance(args.extra, dict) or reserved.intersection(args.extra) or any(
        key in args.extra and args.extra[key] != value for key, value in fixed.items()
    ):
        parser.error("extra JSON must preserve the single greedy, fixed-budget streaming workload")
    cases = json.loads(args.ids_file.read_text())
    if not cases or args.reps < 1:
        parser.error("need at least one prompt and a positive repetition count")
    case_keys = [(case["set"], case["case"]) for case in cases]
    if len(set(case_keys)) != len(cases):
        parser.error("duplicate set/case in prompt file")

    def run(case):
        return measure(args.base, {"model": "m", "max_tokens": 512, **args.extra, **fixed, "prompt": case["ids"]})

    run(cases[0])
    # A later invalid stream must not publish a partial comparison arm.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        pending = Path(directory) / args.out.name
        with pending.open("w") as out:
            for rep in range(args.reps):
                for case in cases:
                    result = run(case)
                    digest = hashlib.sha256(json.dumps(case["ids"], separators=(",", ":")).encode()).hexdigest()
                    result.update(label=args.label, rep=rep, set=case["set"], case=case["case"], prompt_sha256=digest)
                    out.write(json.dumps(result) + "\n")
                    print(
                        f"{args.label} rep {rep} {case['set']}/{case['case']:02d}: {result['decode_tps']:.1f} tok/s "
                        f"ttft {result['ttft_ms']:.0f} ms n {result['n']} chunks {result['chunks']}", flush=True,
                    )
        pending.replace(args.out)


if __name__ == "__main__":
    main()
