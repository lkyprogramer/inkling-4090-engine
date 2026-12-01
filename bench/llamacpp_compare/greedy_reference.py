# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 inkling-4090-engine contributors
"""Freeze input cases, then collect llama.cpp greedy continuations for teacher forcing.

    python3 greedy_reference.py http://127.0.0.1:8080 prompts.json out_dir 500

prompts.json is a list of {"ids": [...]} (chat-template token IDs).
manifest.json records the prompts and token budget before the first request. NN.ids
and ref.json record the prompt plus generated continuation and each raw top-2 margin.
The request ignores EOS by default. --stop-at-eos ID [--stop-at-eos ID ...] records
an explicit terminal-token policy for a reference that returns the final EOS token.
"""
import argparse
import json
from pathlib import Path
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("prompts", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("budget", type=int)
    ap.add_argument("--stop-at-eos", type=int, action="append", default=[])
    a = ap.parse_args()
    items = json.loads(a.prompts.read_text())
    if a.budget < 1 or not items or any(not it["ids"] for it in items):
        ap.error("a positive budget and nonempty prompts are required")
    if any(type(t) is not int or not 0 <= t < 2**32 for it in items for t in it["ids"]):
        ap.error("prompt tokens must be unsigned integers")
    if len(set(a.stop_at_eos)) != len(a.stop_at_eos) or any(not 0 <= t < 2**32 for t in a.stop_at_eos):
        ap.error("terminal tokens must be unique unsigned integers")

    a.outdir.mkdir(parents=True, exist_ok=True)
    ignore_eos = not a.stop_at_eos
    cases = [{"i": i, "ids": it["ids"]} for i, it in enumerate(items)]
    manifest = {"version": 1, "budget": a.budget, "eos_policy": "ignore" if ignore_eos else "stop",
                "eos_ids": a.stop_at_eos, "cases": cases}
    manifest_path = a.outdir / "manifest.json"
    try:
        with manifest_path.open("x") as f:
            json.dump(manifest, f)
    except FileExistsError:
        if json.loads(manifest_path.read_text()) != manifest:
            ap.error("requested inputs differ from the existing manifest")

    refs = []
    for case in cases:
        body = {"prompt": case["ids"], "n_predict": a.budget, "temperature": 0, "top_k": 1,
                "cache_prompt": False, "return_tokens": True, "n_probs": 2, "ignore_eos": ignore_eos}
        request = urllib.request.Request(a.base + "/completion", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            r = json.load(response)
        gen = r["tokens"]
        margins, top1 = [], []
        for cp in r["completion_probabilities"]:
            first, second = cp["top_logprobs"][:2]
            margins.append(first["logprob"] - second["logprob"])
            top1.append(first["id"])
        stop_type = r.get("stop_type")
        if stop_type is None and r.get("stopped_eos") is True:
            stop_type = "eos"
        if stop_type is None and len(gen) == a.budget:
            stop_type = "limit"
        refs.append({"i": case["i"], "plen": len(case["ids"]), "gen": gen, "ref_margin": margins,
                     "ref_top1": top1, "tps": r["timings"]["predicted_per_second"], "stop_type": stop_type})
        (a.outdir / f'{case["i"]:02d}.ids').write_text(" ".join(map(str, case["ids"] + gen)))
    tmp = a.outdir / "ref.json.tmp"
    tmp.write_text(json.dumps(refs, allow_nan=False))
    tmp.replace(a.outdir / "ref.json")
    print("ok", len(refs))


if __name__ == "__main__":
    main()
