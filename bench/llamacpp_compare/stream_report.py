# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 inkling-4090-engine contributors
"""Summarise stream_bench.py JSONL files in a directory: per-configuration means of per-prompt
medians, TTFT and ITL percentiles, and paired CSVs for paired_stats.py
(baseline / candidate decode ms per token, one row per prompt).

    python3 stream_report.py <dir>
    python3 paired_stats.py --input <dir>/pair_llama-ar__astral-ar.csv --output stats.json
"""
import json, sys, statistics as st, csv, os, glob
import math
import re
def workload(label, rows):
    """Return the validated comparison key for each prompt and its repetition set."""
    if not rows:
        raise ValueError(f"{label}: empty comparison arm")
    cases, reps, seen = {}, set(), set()
    for row in rows:
        case = row["set"], row["case"]
        rep = row["rep"]
        if (case, rep) in seen:
            raise ValueError(f"{label}: repeated case {case} in repetition {rep}")
        seen.add((case, rep))
        reps.add(rep)
        digest, prompt, budget = row["prompt_sha256"], row["prompt_tokens"], row["n"]
        if (
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(prompt) is not int or prompt < 1
            or type(budget) is not int or budget < 2
            or row["finish_reason"] != "length"
            or not 0 <= row["ttft_ms"] < row["last_content_ms"] <= row["eof_ms"] < math.inf
            or not math.isclose(row["decode_ms_per_tok"], (row["last_content_ms"] - row["ttft_ms"]) / (budget - 1))
            or not math.isclose(row["decode_tps"], 1000 / row["decode_ms_per_tok"])
        ):
            raise ValueError(f"{label}: invalid measurement for case {case}, repetition {rep}")
        if not row["itl_ms"] or row["chunks"] != len(row["itl_ms"]) + 1 or any(
            not 0 <= v < math.inf for v in row["itl_ms"]
        ):
            raise ValueError(f"{label}: invalid inter-chunk intervals for case {case}, repetition {rep}")
        key = digest, prompt, budget
        if cases.setdefault(case, key) != key:
            raise ValueError(f"{label}: request changed between repetitions for case {case}")
    if reps != set(range(len(reps))) or len(seen) != len(cases) * len(reps):
        raise ValueError(f"{label}: incomplete case/repetition matrix")
    return cases, reps


O = sys.argv[1]
rows = {}
for f in sorted(glob.glob(f"{O}/*.jsonl")):
    lab = os.path.basename(f)[:-6]
    with open(f) as source:
        rows[lab] = [json.loads(line) for line in source]
if not rows:
    sys.exit("no stream benchmark JSONL files")
try:
    workloads = {lab: workload(lab, arm) for lab, arm in rows.items()}
except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
    sys.exit(f"invalid comparison data: {exc}")

# Check every possible comparison before publishing any summary or pair.
references = [label for label in rows if label.startswith("llama-dspark")]
possible_pairs = [("llama-ar", "astral-ar"), ("astral-ar", "astral-dspark")]
possible_pairs += [(label, "astral-dspark") for label in references]
possible_pairs += [("llama-ar", label) for label in references]
for baseline, candidate in possible_pairs:
    if baseline in workloads and candidate in workloads and workloads[baseline] != workloads[candidate]:
        sys.exit(f"{baseline} and {candidate} used different prompts, output budgets or repetitions")

summary, med = {}, {}
for lab, rs in rows.items():
    cases = sorted(workloads[lab][0])
    med[lab] = {c: {"ms": st.median([r["decode_ms_per_tok"] for r in rs if (r["set"], r["case"]) == c]),
                    "ttft": st.median([r["ttft_ms"] for r in rs if (r["set"], r["case"]) == c])} for c in cases}
    itl = [v for r in rs for v in r["itl_ms"]]
    percentiles = st.quantiles(itl, n=100, method="inclusive") if len(itl) > 1 else itl * 99
    tps = [1000 / m["ms"] for m in med[lab].values()]
    reps = sorted(workloads[lab][1])
    rep_means = [st.mean([r["decode_tps"] for r in rs if r["rep"] == k]) for k in reps]
    summary[lab] = {"cases": len(cases), "reps": len(reps), "decode_tps_mean_of_case_medians": round(st.mean(tps), 1),
                    "decode_tps_min_case": round(min(tps), 1), "decode_tps_max_case": round(max(tps), 1),
                    "rep_mean_tps": [round(x, 1) for x in rep_means],
                    "ttft_ms_p50": round(st.median(m["ttft"] for m in med[lab].values()), 1),
                    "itl_ms_p50": round(percentiles[49], 2), "itl_ms_p95": round(percentiles[94], 2),
                    "itl_ms_p99": round(percentiles[98], 2)}
    for s in ("a", "b"):
        v = [1000 / m["ms"] for c, m in med[lab].items() if c[0] == s]
        summary[lab][f"set_{s}_tps"] = round(st.mean(v), 1) if v else None
json.dump(summary, open(f"{O}/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
ld = [l for l in med if l.startswith("llama-dspark")]
best_ld = max(ld, key=lambda l: summary[l]["decode_tps_mean_of_case_medians"]) if ld else None
pairs = [("llama-ar", "astral-ar"), (best_ld, "astral-dspark"), ("astral-ar", "astral-dspark"), ("llama-ar", best_ld)]
for b, c in pairs:
    if b not in med or c not in med:
        continue
    path = f"{O}/pair_{b}__{c}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pair_id", "case_id", "stratum", "baseline_ms", "candidate_ms"])
        for i, cs in enumerate(sorted(med[b])):
            w.writerow([i, f"{cs[0]}{cs[1]:02d}", "decode", f"{med[b][cs]['ms']:.4f}", f"{med[c][cs]['ms']:.4f}"])
    print(path)
