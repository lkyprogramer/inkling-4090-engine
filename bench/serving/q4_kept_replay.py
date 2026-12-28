# SPDX-License-Identifier: Apache-2.0
"""Offline Qwen4 QSA reuse bounds. One complete .kept.u32 dump, one visit, one sequence."""
import argparse
import json
import struct
from pathlib import Path

BLOCK = 4
KEEP = 512
FIRST_SPARSE = (KEEP + 1) * BLOCK - 1
WIDTHS = (2, 4, 8)
INTERVALS = (1, 8, 32)


def read_rows(stream, tokens):
    """The count is checked against the sequence position before reading any variable payload."""
    for p in range(tokens):
        raw = stream.read(4)
        if len(raw) != 4:
            raise ValueError(f"row {p}: incomplete count")
        count, = struct.unpack("<I", raw)
        visible = (p + 1) // BLOCK
        if count != min(KEEP, visible):
            raise ValueError(f"row {p}: wrong kept count")
        raw = stream.read(4 * count)
        if len(raw) != 4 * count:
            raise ValueError(f"row {p}: incomplete block list")
        ids = frozenset(struct.unpack(f"<{count}I", raw))
        if len(ids) != count or any(i >= visible for i in ids):
            raise ValueError(f"row {p}: duplicate or invisible block")
        yield ids
    if stream.read(1):
        raise ValueError("trailing data")


def replay(stream, tokens, start=FIRST_SPARSE, hot_blocks=0):
    if not 1 <= start < tokens or hot_blocks < 0:
        raise ValueError("need 1 <= start < tokens and non-negative hot_blocks")
    # Bound memory by the group widths and refresh intervals, independent of context length.
    groups = {w: dict(groups=0, requested=0, unique=0, dropped_rows=(tokens - start) % w) for w in WIDTHS}
    unions = {w: set() for w in WIDTHS}
    requests = dict.fromkeys(WIDTHS, 0)
    forecasts = {n: dict(refreshes=0, hits=0, missed_new=0, missed_old=0, unused=0) for n in INTERVALS}
    snapshots = {}
    total = cold_total = sparse = 0
    previous = None
    for p, kept in enumerate(read_rows(stream, tokens)):
        if p >= start:
            visible = (p + 1) // BLOCK
            sparse += visible > KEEP
            total += len(kept)
            offset = p - start
            for w, stats in groups.items():
                unions[w].update(kept)
                requests[w] += len(kept)
                if (offset + 1) % w == 0:
                    stats["groups"] += 1
                    stats["requested"] += requests[w]
                    stats["unique"] += len(unions[w])
                    unions[w].clear()
                    requests[w] = 0

            # The newest complete blocks may be served by an independent exact hot window.
            cutoff = visible - hot_blocks
            cold = {i for i in kept if i < cutoff} if hot_blocks else kept
            cold_total += len(cold)
            for n, stats in forecasts.items():
                if offset % n == 0:
                    # At p, only rows through p-1 are known. Track visibility at that same instant.
                    snapshots[n] = previous, p // BLOCK
                    stats["refreshes"] += 1
                predicted, then_visible = snapshots[n]
                missed = cold - predicted
                new = sum(i >= then_visible for i in missed)
                stats["hits"] += len(cold) - len(missed)
                stats["missed_new"] += new
                stats["missed_old"] += len(missed) - new
                predicted_cold = sum(i < cutoff for i in predicted) if hot_blocks else len(predicted)
                stats["unused"] += predicted_cold - (len(cold) - len(missed))
        previous = kept

    return dict(schema="qwen4.kept_replay.v1", tokens=tokens, start=start, sparse_rows=sparse,
                block_tokens=BLOCK, keep=KEEP, requested=total, groups=groups,
                hot_blocks=hot_blocks, cold_requested=cold_total, forecasts=forecasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--tokens", required=True, type=int, help="expected total rows from position zero")
    parser.add_argument("--start", type=int, default=FIRST_SPARSE, help="first measured row (zero-based)")
    parser.add_argument("--hot-blocks", type=int, default=0, help="exclude newest complete blocks from forecasts")
    args = parser.parse_args()
    try:
        with args.trace.open("rb") as stream:
            report = replay(stream, args.tokens, args.start, args.hot_blocks)
    except OSError as exc:
        parser.error(f"cannot read trace (errno {exc.errno})")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
