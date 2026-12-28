#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate complete Qwen4 request traces without emitting request or token data."""
import argparse
from collections import Counter, defaultdict
import json
import sys


def require(condition):
    if not condition:
        raise ValueError("invalid or incomplete Qwen4 trace")


def count(value):
    require(type(value) is int and value >= 0)
    return value


def record_rounds(data, totals, widths):
    rounds = data.get("round_log")
    if rounds is None:
        totals["unlogged_requests"] += 1
        totals["unlogged_rounds"] += data["rounds"]
        return
    require(isinstance(rounds, list) and len(rounds) == data["rounds"])
    forced = data.get("think_forced", False)
    require(type(forced) is bool)
    accepted = 0
    previous = None
    for row in rounds:
        require(isinstance(row, list) and len(row) in (7, 8))
        pos, drafts, acc, kept, propose, verify, lookup = row[:7]
        for n in (pos, acc, kept, propose, verify, lookup):
            count(n)
        require(lookup <= 1 and (len(row) == 7 or count(row[7]) == 1))
        require(isinstance(drafts, list) and kept <= acc <= len(drafts))
        require(all(count(t) < 2**32 for t in drafts))
        accepted += acc
        totals["verified_drafts"] += len(drafts)
        totals["kept_drafts"] += kept
        totals["trimmed_drafts"] += acc - kept
        totals["anchor_rows"] += 1
        totals["moving_rounds"] += len(row) == 8
        source = "lookup" if lookup else "model"
        bucket = widths[source, len(drafts)]
        bucket["rounds"] += 1
        if previous:
            before, a, k, prev = previous
            require(pos >= before + 1 + k)
            # An accepted terminal draft can end judging before the first mismatch.
            # Only infer a rejection if decode actually continued at the next anchor.
            if forced or pos != before + 1 + k or k != a:
                prev["excluded_nonterminal"] += 1
            else:
                prev["continuous"] += 1
                prev["accepted_lengths"][a] += 1
        previous = pos, acc, kept, bucket
    if previous:
        previous[-1]["terminal"] += 1
    require(accepted == data["accepted"])
    totals["logged_accepted_drafts"] += accepted


def new_bucket():
    return dict(rounds=0, terminal=0, excluded_nonterminal=0, continuous=0,
                accepted_lengths=Counter())


def positions(width, bucket):
    # At depth i (one based), only a prefix of at least i-1 got as far as this test.
    histogram = bucket.pop("accepted_lengths")
    reached = bucket["continuous"]
    out = []
    for i in range(width):
        passed = reached - histogram[i]
        out.append({"reached": reached, "accepted": passed})
        reached = passed
    return out


def add_end(data, modes, widths, excluded):
    phase, finish = data["phase"], data["finish"]
    require(phase in ("queue", "worker"))
    if phase == "queue" or finish in ("error", "cancelled"):
        require(finish == "cancelled" or (phase == "worker" and finish == "error"))
        excluded[finish] += 1
        return
    require(finish in ("stop", "length"))
    mode = data["mode"]
    n, accepted = count(data["rounds"]), count(data["accepted"])
    if mode == "" and n == accepted == 0:
        excluded["no_decode"] += 1
        return
    require(mode in ("spec", "spec-sampled", "plain", "plain-sampled"))
    require(n or not accepted)
    require(mode.startswith("spec") or n == 0)
    totals = modes[mode]
    totals["requests"] += 1
    totals["verify_rounds"] += n
    totals["accepted_drafts"] += accepted
    if "merged" in data:
        m = data["merged"]
        require(isinstance(m, list) and len(m) == 4)
        hits, members, rows, left = map(count, m)
        require(hits <= n and hits <= members <= rows and (hits or not (rows or left)))
        totals["merged_reported_requests"] += 1
        totals["merged_requests"] += hits > 0
        totals["merged_member_rounds"] += hits
        totals["left_out_drafts"] += left
    else:
        totals["merged_unknown_requests"] += 1
        totals["merged_unknown_rounds"] += n
    record_rounds(data, totals, widths[mode])


def summarize(lines, expected_requests):
    require(count(expected_requests) > 0)
    pending, ended, prompted = set(), set(), set()
    modes, excluded = defaultdict(Counter), Counter()
    widths = defaultdict(lambda: defaultdict(new_bucket))
    for line in lines:
        row = json.loads(line)
        require(isinstance(row, dict) and count(row["version"]) == 1)
        key = row["boot"], row["request_id"]
        require(all(isinstance(x, str) and x for x in key))
        event, data = row["event"], row["data"]
        require(isinstance(data, dict) and key not in ended)
        if event == "request_queued":
            require(key not in pending)
            pending.add(key)
        elif event == "request_end":
            require(key in pending)
            pending.remove(key)
            ended.add(key)
            add_end(data, modes, widths, excluded)
        else:
            # The prompt can be recorded before the queue event.
            require(event == "request_prompt" and key not in prompted)
            prompted.add(key)
    require(not pending and prompted <= ended and len(ended) == expected_requests)
    for mode, totals in modes.items():
        groups = []
        for (source, width), bucket in sorted(widths[mode].items()):
            depth = positions(width, bucket)
            groups.append(dict(source=source, width=width, **bucket, positions=depth))
        totals["by_width"] = groups
    return dict(ends=len(ended), excluded=dict(excluded), modes=dict(modes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file")
    p.add_argument("--expected-requests", type=int, required=True)
    args = p.parse_args()
    try:
        with open(args.file, "rb") as stream:
            report = summarize(stream, args.expected_requests)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        print("Cannot read a complete Qwen4 request trace with the expected count.", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
