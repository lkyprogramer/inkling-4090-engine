# SPDX-License-Identifier: Apache-2.0
"""Report client pauses and, when supported, contemporaneous Qwen4 host turns."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path


# Both mixed probes wait for all four clients before starting the next trial.
# Within a trial, use the probe's fixed class and budget, never completion order.
ROLES = {
    "main": ("interactive", 520),
    "background": ("background", 480),
    "long": ("background", 64),
    "short": ("interactive", 96),
}
WARMUP = ("interactive", 64)
INVALID = (KeyError, TypeError, ValueError, OverflowError, OSError)


def require(condition):
    if not condition:
        raise ValueError("inconsistent mixed probe")


def count(value):
    require(type(value) is int and value >= 0)
    return value


def duration(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    return value


def read_clients(path):
    lines = path.read_text().splitlines()
    require(lines and lines.pop() == "MIX_OK" and len(lines) in (4, 12))
    trials = []
    for line in lines:
        row = json.loads(line)
        require(count(row["trial"]) == len(trials) and len(row["roles"]) == len(ROLES))
        elapsed = duration(row["elapsed_s"]) * 1000
        roles = dict(zip(ROLES, row["roles"]))
        for role, client in roles.items():
            require(count(client["usage"]) == ROLES[role][1])
            start, finish = duration(client["ttft_ms"]), duration(client["finish_ms"])
            gaps = client["gaps"]
            require(isinstance(gaps, list) and len(gaps) >= 3)
            require(start + math.fsum(map(duration, gaps)) <= finish + .001 and finish <= elapsed + .001)
        skew = row.get("skew")
        if len(lines) == 4:
            require("skew" not in row)
        else:
            require(type(skew) in (int, float) and skew == (0, -.02, .02)[len(trials) // 4])
        trials.append((None if skew is None else round(skew * 1000), roles))
    return trials


def summarize(trials):
    def p95(values):
        return round(sorted(values)[math.ceil(.95 * len(values)) - 1], 3)

    summary = {}
    for role in ROLES:
        clients = [roles[role] for _, roles in trials]
        worst = [max(c["gaps"]) for c in clients]
        summary[role] = dict(
            ttft_p95_ms=p95([c["ttft_ms"] for c in clients]),
            gap12_p95_ms=p95([c["gaps"][0] for c in clients]),
            worst_gap_p95_ms=p95(worst),
            worst_gap_max_ms=round(max(worst), 3),
            silence_max_ms=round(max(max(worst), max(c["ttft_ms"] for c in clients)), 3),
            finish_p95_ms=p95([c["finish_ms"] for c in clients]),
        )
    return summary


@dataclass(frozen=True)
class Worker:
    prompt: int
    fresh: int
    queued_to_end: int
    first: int | None


def read_workers(path, n):
    # elapsed_us has a different origin for every request. Only subtract stamps
    # with the same boot and request ID. Do not retain prompt or output arrays.
    pending, seen, batches = {}, set(), []
    boot = None
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            event = row["event"]
            if event not in ("request_queued", "request_end"):
                continue
            key, stamp, data = row["request_id"], count(row["elapsed_us"]), row["data"]
            require(isinstance(key, str) and key and count(row["version"]) == 1)
            require(isinstance(row["boot"], str) and row["boot"])
            if boot is None:
                boot = row["boot"]
            require(row["boot"] == boot)
            if event == "request_queued":
                require(key not in seen)
                if not seen or (len(seen) - 1) % len(ROLES) == 0:
                    require(not pending)
                    batches.append({})
                identity = data["class"], count(data["max_tokens"])
                pending[key] = (identity, count(data["prompt_tokens"]), stamp)
                seen.add(key)
                continue
            identity, prompt, queued = pending.pop(key)
            require(data["phase"] == "worker" and data["finish"] == "length")
            require(identity == (data["class"], count(data["worker_enqueued_tokens"])))
            require(identity not in batches[-1] and count(data["prompt_tokens"]) == prompt)
            reused = count(data["reused_tokens"])
            require(reused <= prompt and queued <= stamp)
            first = None
            if data.get("first_ms_scope") == "worker_start_to_first_send":
                first = round(duration(data["first_ms"]) * 1000)
                require(first <= stamp - queued + 1)
            batches[-1][identity] = Worker(prompt, prompt - reused, stamp - queued, first)
    require(not pending and len(batches) == n + 1 and set(batches[0]) == {WARMUP})
    require(all(set(batch) == set(ROLES.values()) for batch in batches[1:]))
    return [{name: batch[key] for name, key in ROLES.items()} for batch in batches[1:]]


@dataclass(frozen=True)
class Turn:
    start: int
    end: int
    before: int
    after: int
    heads: int


@dataclass
class Prefill:
    kind: str
    prompt: int
    turns: list[Turn]
    emit: int | None = None


def read_trace(path, n):
    # One worker logs EMIT inside the final prefill turn, then prints TRACE.
    # An overlap or a duplicate contradicts that collector. Never sum it.
    groups = {}
    last_end, pending = 0, None
    with path.open() as source:
        for line in source:
            if not line.startswith(("TRACE", "EMIT")):
                continue
            fields = line.split()
            require(fields[0] in ("TRACE", "EMIT"))
            if fields[0] == "EMIT":
                _, stamp, prompt = fields
                require(pending is None)
                pending = (int(stamp), int(prompt))
                continue
            _, t0, t1, key, kind, size, left, rest, heads, vi, vb, sent = fields
            start, end, ident, prompt, before, after, waiting, emitted = map(
                int, (t0, t1, key, size, left, rest, heads, sent))
            require(last_end <= start < end and ident > 0 and kind in ("I", "B"))
            require(waiting >= 0 and math.isfinite(float(vi)) and math.isfinite(float(vb)))
            last_end = end
            if ident not in groups:
                groups[ident] = Prefill(kind, prompt, [])
            group = groups[ident]
            require((kind, prompt) == (group.kind, group.prompt))
            if before == 0:  # The probe samples only some solo decode rounds.
                require(after == 0 and group.emit is not None and pending is None)
                continue
            require(group.emit is None and 0 <= after < before <= prompt)
            require(not group.turns or group.turns[-1].after == before)
            require(emitted == int(after == 0))
            if after == 0:
                require(pending is not None and pending[1] == prompt and start <= pending[0] <= end)
                group.emit, pending = pending[0], None
            require(pending is None)
            group.turns.append(Turn(start, end, before, after, waiting))
    require(pending is None)
    if not groups:
        return None
    require(len(groups) == 1 + len(ROLES) * n and all(g.emit is not None for g in groups.values()))
    ordered = list(groups.values())
    require(ordered[0].kind == "I")
    return [ordered[i:i+len(ROLES)] for i in range(1, len(ordered), len(ROLES))]


def client_stamps(client):
    origin, first, second = (count(client[k]) for k in ("origin_us", "first_us", "second_us"))
    require(0 < origin <= first <= second)
    # The client rounds the first and second monotonic offsets independently.
    require(abs(first - origin - 1000 * client["ttft_ms"]) <= .500001)
    require(abs(second - origin - 1000 * (client["ttft_ms"] + client["gaps"][0])) <= .500001)
    finish = origin + round(1000 * client["finish_ms"])
    require(second <= finish)
    return origin, first, finish


def clock_windows(trials):
    previous_end = 0
    windows = []
    for _, roles in trials:
        stamps = {name: client_stamps(client) for name, client in roles.items()}
        require(min(t[0] for t in stamps.values()) >= previous_end)
        previous_end = max(t[2] for t in stamps.values())
        windows.append(stamps)
    return windows


def align(stamps, workers, groups):
    # TRACE IDs are scheduler-local. EMIT has only a prompt length. Reject
    # same-length peers even if their first sends happen far apart.
    require(len({w.prompt for w in workers.values()}) == len(ROLES))
    by_prompt = {g.prompt: g for g in groups}
    require(len(by_prompt) == len(ROLES))
    prefill = []
    for role, (origin, first, finish) in stamps.items():
        worker = workers[role]
        group = by_prompt[worker.prompt]
        expected_class, _ = ROLES[role]
        require(group.kind == expected_class[0].upper())
        require(origin <= group.turns[0].start <= group.emit <= first)
        require(group.turns[-1].end <= finish and worker.queued_to_end <= finish - origin + 1)
        require(group.turns[-1].end - group.turns[0].start <= worker.queued_to_end + 1)
        if worker.first is not None:
            require(worker.first <= group.emit - origin + 1)
        # trace_start precedes prepare(), which can still restore a prefix.
        # On that first turn the raw 'before' may be the entire prompt.
        left = worker.fresh
        require(group.turns[0].before in (left, worker.prompt))
        for turn in group.turns:
            require(left > turn.after)
            prefill.append((role, turn, left - turn.after))
            left = turn.after
        require(left == 0)
    lag = stamps["short"][1] - by_prompt[workers["short"].prompt].emit
    return lag, sorted(prefill, key=lambda x: x[1].start)


def pauses(client, aligned):
    # Select the initial wait, the first gap, and the worst gap once each.
    # Later arrivals are reconstructed by rounding cumulative times only once.
    gaps = client["gaps"]
    worst = gaps.index(max(gaps)) + 1
    first = client.get("first_us") if aligned else round(client["ttft_ms"] * 1000)
    origin = client["origin_us"] if aligned else 0
    times = [origin, first]
    elapsed = client["ttft_ms"]
    for gap in gaps[:worst]:
        elapsed += gap
        times.append(origin + round(elapsed * 1000))
    if aligned:
        times[2] = client["second_us"]
    windows = []
    turns = {}
    for i in sorted({0, 1, worst}):
        start, end = times[i:i+2]
        overlap = defaultdict(int)
        if aligned:
            for role, turn, rows in aligned[1]:
                used = min(end, turn.end) - max(start, turn.start)
                if used > 0:
                    overlap[role] += used
                    turns[turn] = dict(role=role, start_us=turn.start - first, end_us=turn.end - first,
                                       rows=rows, runnable_prefills=turn.heads)
        windows.append(dict(after_text=i, duration_us=end - start,
                            prefill_us=dict(overlap) if aligned else None,
                            unknown_us=end - start - sum(overlap.values())))
    return dict(worst_after_text=worst, windows=windows, prefill_turns=list(turns.values()) if aligned else None,
                emit_to_first_text_us=aligned[0] if aligned else None)


def report(path, same_clock=False):
    require(path.name.endswith("_mix.txt"))
    stem = path.name[:-len("_mix.txt")]
    trials = read_clients(path)
    requests = path.with_name(stem + "_mix_requests.jsonl")
    server = path.with_name(stem + "_server.log")
    workers = trace = None
    try:
        workers = read_workers(requests, len(trials))
        worker_status = "matched"
    except FileNotFoundError:
        worker_status = "missing"
    except INVALID:
        worker_status = "invalid"
    status = "unconfirmed_clock"
    if same_clock:
        try:
            trace = read_trace(server, len(trials))
            status = "absent" if trace is None else "unmatched"
        except FileNotFoundError:
            status = "missing"
        except INVALID:
            status = "invalid"
    if trace and workers:
        try:
            stamps = clock_windows(trials)
        except INVALID:
            trace = None
            status = "missing_or_inconsistent_clock"
    late, by_skew = [], defaultdict(list)
    for i, (skew, roles) in enumerate(trials):
        by_skew[skew].append((skew, roles))
        worker = workers[i]["short"] if workers else None
        aligned = None
        evidence = status
        if trace and workers:
            try:
                aligned = align(stamps[i], workers[i], trace[i])
                evidence = "matched"
            except INVALID:
                evidence = "ambiguous_or_inconsistent"
        late.append(dict(trial=i, skew_ms=skew, trace=evidence,
                         queued_to_worker_end_us=worker.queued_to_end if worker else None,
                         worker_start_to_first_send_us=worker.first if worker else None,
                         **pauses(roles["short"], aligned)))
    return dict(trials=len(trials), worker=worker_status, summary=summarize(trials),
                by_skew=[dict(skew_ms=k, trials=len(v), short=summarize(v)["short"])
                         for k, v in by_skew.items()],
                unmeasured=["queue_wait", "commit_time", "gpu_completion", "sse_write"],
                late_interactive=late)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mix", type=Path, help="one complete <arm>_mix.txt")
    parser.add_argument("--same-clock", action="store_true",
                        help="confirm diagnostic client and server share a stable Unix clock")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.mix, args.same_clock), allow_nan=False, indent=2))
    except INVALID:
        parser.exit(1, "Invalid or unreadable mixed client capture.\n")


if __name__ == "__main__":
    main()
