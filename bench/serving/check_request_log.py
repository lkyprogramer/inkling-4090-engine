# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
"""Check one completed request in ASTRAL_REQUEST_LOG JSONL."""
import argparse
import json
from pathlib import Path


def read_request(path, request_id, boot=None):
    with path.open() as f:
        rows = [r for line in f if (r := json.loads(line))["request_id"] == request_id
                and (boot is None or r["boot"] == boot)]
    if not rows or len({r["boot"] for r in rows}) != 1:
        raise ValueError("request missing or appears in several boots")
    if any(r["version"] != 1 for r in rows):
        raise ValueError("unknown request log version")
    return rows


def inspect(rows):
    names = [r["event"] for r in rows]
    if names[0] != "request_queued" or names[-1] != "request_end" or names.count("request_end") != 1:
        raise ValueError("request has no unique ordered start/end")
    queued, end = rows[0]["data"], rows[-1]["data"]
    prompt_tokens, budget = queued["prompt_tokens"], queued["max_tokens"]
    phase, finish = end["phase"], end["finish"]
    no_work = prompt_tokens == 0 or budget == 0
    if names == ["request_queued", "request_end"]:
        if (end["committed_end"], end["worker_enqueued_tokens"]) != (0, 0):
            raise ValueError("request ended without KV layout but reports work")
        if (phase, finish) in (("queue", "cancelled"), ("worker", "error")):
            return end
        if (phase, finish) == ("worker", "length") and no_work:
            return end
    if len(names) < 3 or names[1] != "kv_layout" or phase != "worker":
        raise ValueError("missing worker KV layout")
    layout = rows[1]["data"]
    visits = layout["visits"]
    if (layout["mode"] != queued["mode"] or not visits or layout["capacity"] <= 0
            or [v["visit"] for v in visits] != list(range(len(visits)))
            or len({v["slot"] for v in visits}) != len(visits)
            or len({(v["layer"], v["core_pass"]) for v in visits}) != len(visits)
            or any(not 0 < v["physical_rows"] <= layout["capacity"] for v in visits)):
        raise ValueError("inconsistent KV layout or duplicate visit")
    committed = prefill_committed = blocks = rounds = offered = 0
    primed = cancelled = False
    for r in rows[2:-1]:
        name, d = r["event"], r["data"]
        if cancelled:
            raise ValueError("work after cancellation")
        if name == "prefill_block":
            target, draft = d["target_graph_launches"], d["draft_graph_launches"]
            target_complete = d["target_path"] in ("eager", "graph")
            draft_complete = draft == 1
            stop = d["cancelled_before"]
            block_end = committed + d["rows"]
            if (primed or d["block"] != blocks or d["begin"] != committed
                    or not 0 < d["rows"] <= layout["tmax"] or block_end > prompt_tokens
                    or target != int(d["target_path"] == "graph") or draft not in (0, 1)
                    or draft_complete != (target_complete and stop not in ("target", "draft") and queued["mode"] == "spec")
                    or stop not in (None, "target", "draft", "commit")
                    or target_complete != (stop != "target")
                    or d["target_consumed_end"] != (block_end if target_complete else committed)
                    or d["committed_end"] != (block_end if stop is None else committed)):
                raise ValueError("invalid or duplicate prefill block/launch")
            blocks += 1
            prefill_committed = d["committed_end"]
            cancelled = stop is not None
        elif name == "spec_prime":
            if (primed or queued["mode"] != "spec" or committed != prompt_tokens
                    or d["next_anchor_pos"] != committed or d["graph_launches"] != 1):
                raise ValueError("invalid or duplicate first draft launch")
            primed = True
            offered += 1
            continue
        elif name == "verify_commit":
            end_eval = d["target_consumed_end"]
            accepted = d["accepted_drafts"]
            if (not primed or d["begin"] != committed or d["graph_launches"] != 1
                    or not 0 <= accepted < end_eval - committed <= 8 or end_eval > layout["capacity"]
                    or d["returned_tokens"] != accepted + 1 or d["committed_end"] != committed + accepted + 1
                    or d["next_anchor_pos"] != d["committed_end"]):
                raise ValueError("invalid or duplicate verify/commit launch")
            rounds += 1
            offered += d["returned_tokens"]
        else:
            raise ValueError(f"unexpected request event {name!r}")
        committed = d["committed_end"]
    enqueued = end["worker_enqueued_tokens"]
    if (finish not in ("cancelled", "length", "stop", "error")
            or not 0 <= enqueued <= budget
            or not committed <= end["committed_end"] <= layout["capacity"]
            or (queued["mode"] == "spec" and (end["committed_end"] != committed or enqueued > offered))
            or (cancelled and finish != "cancelled")):
        raise ValueError("worker finish disagrees with observed boundaries")
    if finish in ("stop", "length"):
        if no_work or prefill_committed != prompt_tokens:
            raise ValueError("normal worker finish requires a complete prefill")
        if queued["mode"] == "spec" and not primed:
            raise ValueError("normal speculative finish requires the first draft launch")
        # The HTTP API admits only budgets within request_room(), including verify headroom.
        if finish == "length" and enqueued != budget:
            raise ValueError("length finish did not enqueue the admitted token budget")
    return {**end, "prefill_blocks": blocks, "verify_rounds": rounds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("request_id")
    ap.add_argument("--boot")
    a = ap.parse_args()
    try:
        print(json.dumps(inspect(read_request(a.file, a.request_id, a.boot)), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as err:
        ap.exit(1, f"request trace: {err}\n")


if __name__ == "__main__":
    main()
