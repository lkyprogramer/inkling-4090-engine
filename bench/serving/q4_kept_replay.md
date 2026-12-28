# Offline replay of Qwen4 QSA block selections

Use `q4_kept_replay.py` on an existing `<out>.L<visit>.kept.u32` from
`qwen4-gpu --dump-layers ... --kept-only` or the matching reference.
Replay reads one contiguous sequence from position zero for **one visit and
one slot**. Use the independently recorded total token count. The dump does
not encode boundaries, identity or model geometry. Never concatenate files.
The script prints aggregate JSON only and requires Python's standard library.

~~~sh
python3 -IB bench/serving/test_q4_kept_replay.py
python3 -IB bench/serving/q4_kept_replay.py "$TRACE" --tokens 6144 --start 4096
python3 -IB bench/serving/q4_kept_replay.py "$TRACE" --tokens 6144 --start 4096 --hot-blocks 256
~~~

Each zero-based position p has a little-endian u32 count followed by that
many distinct little-endian u32 block IDs. The visible complete block count
is floor((p + 1) / 4). The dump keeps the smaller of this count and 512.
All records, including the unmeasured prefix, must be valid. Partial final
blocks and other layers' state are outside the file. The default first
measured position is 2051, the first row where a complete block can be
excluded. Set `--start` to align a different range, ending at the last row.

- `groups[w]` partitions measured rows into consecutive disjoint groups of
  width 2, 4 or 8. Within each group, count all complete block references and
  the cardinality of their union. Sum these two counters separately.
  `1 - unique / requested` bounds the fraction of references a perfect
  shared read could avoid. The exact per-row selections must still be
  enforced. Final partial groups are excluded and reported as `dropped_rows`.
- `forecasts[n]` freezes the entire selection of the row immediately before
  each interval of 1, 8 or 32 rows. The first snapshot comes from
  `start - 1`. For each measured row, optionally remove the newest
  `--hot-blocks` complete blocks from both demand and prediction. This
  changes only the forecast. `hits / cold_requested` is reference coverage.
  Each missed block was either still incomplete or invisible at snapshot
  time (`missed_new`), or already visible but unselected (`missed_old`).
  Both categories require exact backfill. `unused` counts predicted cold
  references outside the current selection per row, including repeats.
  The final interval can be partial. Ratios with a zero denominator are
  undefined.

The widths represent hypothetical consumers of the same sequence. The
forecast has no knowledge of future queries, weights or timing. These
counts do not establish actual launch boundaries, DRAM traffic, offload
latency, cache residency, attention accuracy or end-to-end performance.
They do not simulate the HKV retrieval algorithm. Compare traces from
independent prompts and longer contexts before choosing a kernel.
