# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 inkling-4090-engine contributors
"""V5 / V6 / V7 against greedy_reference.py, using a frozen input manifest.

    astral score <model> $(cat NN.ids) > score_NN.txt
    astral cmp-prefill <model> $(cat NN.ids) > cmp_NN.txt
    python3 teacher_forced_verdicts.py <dir> [--manifest PATH]

V5: the first disagreement in the first 128 generated tokens has reference margin < 0.5.
V6: every disagreement has margin <= 1.0 (both Astral's and the reference's margin).
V7: argmax equal, optionally with calibrated --v7-near-max / --v7-kl-max thresholds in
raw-logit and float64 full-vocabulary KL units respectively. G2 uses --v56-only.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

POLICY = "tfv-2"
SCORE = re.compile(r"pos\s+(\d+)\s+next\s+(\d+)\s+want\s+(\d+)\s+(?:(XX)\s+)?margin (\S+)\s+logit\[want\] (\S+)")
CMP = re.compile(r"(\d+) tokens: max \|logit diff\| (\S+); argmax step \((\d+), (\S+)\) prefill \((\d+), (\S+)\)")
DIAG = re.compile(r"near-top max \|diff\| (\S+) at \d+ \(step (\S+) prefill (\S+)\); largest at \d+ \(step (\S+) prefill (\S+)\); KL\(step\|\|prefill\) (\S+)")


def load(path):
    def reject(name):
        raise ValueError(f"{path}: non-finite constant {name}")

    def unique(fields):
        result = dict(fields)
        if len(result) != len(fields):
            raise ValueError(f"{path}: duplicate JSON key")
        return result

    return json.loads(path.read_text(), parse_constant=reject, object_pairs_hook=unique)


def token_ids(value):
    if not isinstance(value, list) or any(type(i) is not int or not 0 <= i < 2**32 for i in value):
        raise ValueError("invalid token list")
    return value


def finite(value, nonnegative=False):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (nonnegative and value < 0):
        raise ValueError(f"invalid finite number: {value!r}")
    return value


def read_manifest(path):
    manifest = load(path)
    if manifest["version"] != 1 or type(manifest["budget"]) is not int or manifest["budget"] <= 0:
        raise ValueError("unsupported manifest version or invalid budget")
    if manifest["eos_policy"] not in {"ignore", "stop"}:
        raise ValueError("invalid EOS policy")
    eos = token_ids(manifest["eos_ids"])
    if len(set(eos)) != len(eos) or (manifest["eos_policy"] == "stop" and not eos):
        raise ValueError("invalid terminal tokens")
    cases = {}
    for case in manifest["cases"]:
        i = case["i"]
        if type(i) is not int or i < 0 or i in cases or not token_ids(case["ids"]):
            raise ValueError(f"invalid or duplicate case {i!r}")
        cases[i] = case["ids"]
    if not cases:
        raise ValueError("manifest has no cases")
    return cases, manifest["budget"], manifest["eos_policy"], set(eos)


def check_reference(r, budget, eos_policy, eos_ids):
    gen = token_ids(r["gen"])
    top1 = token_ids(r["ref_top1"])
    margins = r["ref_margin"]
    if not isinstance(margins, list) or not 0 < len(gen) <= budget or len(top1) != len(gen) or len(margins) != len(gen):
        raise ValueError("reference continuation and top-2 evidence have wrong lengths")
    for margin in margins:
        finite(margin, nonnegative=True)
    if eos_policy == "ignore":
        if len(gen) != budget or r.get("stop_type", "limit") != "limit":
            raise ValueError(f"reference expected all {budget} tokens with EOS ignored")
    elif r.get("stop_type") == "eos":
        if gen[-1] not in eos_ids or any(i in eos_ids for i in gen[:-1]):
            raise ValueError("reference EOS must be a frozen terminal token at the last position")
    elif len(gen) != budget or r.get("stop_type") != "limit" or any(i in eos_ids for i in gen):
        raise ValueError("reference did not reach its budget or a declared EOS")
    if "tps" in r:
        finite(r["tps"], nonnegative=True)
    return gen


def score_positions(path, tokens):
    positions = {}
    totals = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if re.match(r"pos\b", line):
            m = SCORE.fullmatch(line)
            if not m:
                raise ValueError(f"{path.name}: invalid score row")
            p, nxt, want = map(int, m.groups()[:3])
            margin = finite(float(m[5]), nonnegative=True)
            finite(float(m[6]))
            if p >= len(tokens) - 1 or p in positions or want != tokens[p + 1] or bool(m[4]) != (nxt != want):
                raise ValueError(f"{path.name}: duplicate or incorrect score position {p}")
            positions[p] = nxt, margin
        elif re.match(r"agreement\b", line):
            m = re.fullmatch(r"agreement (\d+)/(\d+)", line)
            if not m:
                raise ValueError(f"{path.name}: malformed score total")
            totals.append(tuple(map(int, m.groups())))
    if len(positions) != len(tokens) - 1:
        raise ValueError(f"{path.name}: {len(positions)} score positions, expected {len(tokens) - 1}")
    agreed = sum(nxt == tokens[p + 1] for p, (nxt, _) in positions.items())
    if totals != [(agreed, len(tokens) - 1)]:
        raise ValueError(f"{path.name}: missing, duplicate or inconsistent score total")
    return positions


def cmp_prefill(path, count):
    lines = [line.strip() for line in path.read_text().splitlines()]
    summaries = [line for line in lines if "tokens: max |logit diff|" in line]
    diagnostics = [line for line in lines if line.startswith("near-top")]
    summary = CMP.fullmatch(summaries[0]) if len(summaries) == 1 else None
    diag = DIAG.fullmatch(diagnostics[0]) if len(diagnostics) == 1 else None
    if not summary or int(summary[1]) != count or not diag:
        raise ValueError(f"{path.name}: missing, duplicate or malformed cmp-prefill evidence")
    diff = finite(float(summary[2]), nonnegative=True)
    finite(float(summary[4]))
    finite(float(summary[6]))
    near = finite(float(diag[1]), nonnegative=True)
    for value in diag.groups()[1:-1]:
        finite(float(value))
    kl = finite(float(diag[6]))
    return summary[3] == summary[5], diff, near, kl


def judge(directory, manifest, near_max=None, kl_max=None, v56_only=False):
    rows, ok, errors = [], {"V5": True, "V6": True, "V7": True}, []
    try:
        cases, budget, eos_policy, eos_ids = read_manifest(manifest)
        ref = {}
        for r in load(directory / "ref.json"):
            i = r["i"]
            if type(i) is not int or i not in cases or i in ref:
                raise ValueError(f"unexpected or duplicate reference case {i!r}")
            ref[i] = r
        if ref.keys() != cases.keys():
            raise ValueError(f"missing reference cases: {sorted(cases.keys() - ref.keys())}")
        files = [(f"{i:02d}.ids", f"score_{i:02d}.txt", f"cmp_{i:02d}.txt") for i in cases]
        for column, glob in enumerate(("*.ids", "score_*.txt", "cmp_*.txt")):
            expected = {names[column] for names in files}
            actual = {p.name for p in directory.glob(glob)}
            if actual != expected:
                raise ValueError(f"{glob}: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
    except (OSError, ValueError, TypeError, KeyError) as err:
        errors.append(str(err))
    if not errors:
        for i, (ids_file, score_file, cmp_file) in zip(cases, files):
            try:
                r, prompt = ref[i], cases[i]
                plen = len(prompt)
                if type(r["plen"]) is not int or r["plen"] != plen:
                    raise ValueError("reference prompt length differs from manifest")
                gen = check_reference(r, budget, eos_policy, eos_ids)
                tokens = token_ids(list(map(int, (directory / ids_file).read_text().split())))
                if tokens != prompt + gen:
                    raise ValueError("forced sequence differs from frozen prompt or reference continuation")
                positions = score_positions(directory / score_file, tokens)
                bad = []
                for g, (top1, margin) in enumerate(zip(r["ref_top1"], r["ref_margin"])):
                    nxt, astral_margin = positions[plen - 1 + g]
                    if nxt != top1:
                        bad.append((g, astral_margin, margin))
                first = bad[0] if bad else None
                v5 = first is None or first[0] >= 128 or first[2] < 0.5
                v6 = all(max(am, rm) <= 1.0 for _, am, rm in bad)
                v7, diff, near, kl = cmp_prefill(directory / cmp_file, len(tokens))
                v7 = v7 and (near_max is None or near <= near_max) and (kl_max is None or kl <= kl_max)
                for key, result in (("V5", v5), ("V6", v6), ("V7", v7)):
                    ok[key] &= result
                rows.append({
                    "i": i, "plen": plen, "n_gen_checked": len(gen), "generated_range": [plen - 1, plen + len(gen) - 2],
                    "ignore_eos_forced": sum(x != y for x, y in zip(gen, r["ref_top1"])),
                    "disagree": [{"gen_pos": g, "astral_margin": am, "ref_margin": rm} for g, am, rm in bad],
                    "v5_first_div": None if first is None else first[0], "v5": v5, "v6": v6, "v7": v7,
                    "v7_full_vocab_max_diff": diff, "v7_near_top_max_diff": near, "v7_kl_step_prefill": kl,
                })
            except (OSError, ValueError, TypeError, KeyError) as err:
                errors.append(f"case {i}: {err}")
    if errors:
        ok = {name: False for name in ok}
    return {"policy": POLICY, "v7_near_max": near_max, "v7_kl_max": kl_max, **ok, "errors": errors,
            "pass": not errors and ok["V5"] and ok["V6"] and (v56_only or ok["V7"]), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--v7-near-max", type=float)
    ap.add_argument("--v7-kl-max", type=float)
    ap.add_argument("--v56-only", action="store_true")
    a = ap.parse_args()
    if a.v56_only and (a.v7_near_max is not None or a.v7_kl_max is not None):
        ap.error("V7 thresholds require V7 to be judged")
    for threshold in (a.v7_near_max, a.v7_kl_max):
        if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
            ap.error("thresholds must be finite and nonnegative")
    result = judge(a.dir, a.manifest or a.dir / "manifest.json", a.v7_near_max, a.v7_kl_max, a.v56_only)
    print(json.dumps(result, indent=1, allow_nan=False))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
