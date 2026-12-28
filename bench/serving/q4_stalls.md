# Qwen4 mixed-stream pauses

Run [q4_stalls.py](q4_stalls.py) on the host that holds the synthetic mixed
probe logs. It uses only the Python standard library and writes JSON to stdout.
No model or running server is needed.

```sh
python3 -IB bench/serving/q4_stalls.py "$LEGACY/B1_mix.txt"
python3 -IB bench/serving/q4_stalls.py "$DIAG/T1_mix.txt" --same-clock
python3 -IB -m unittest discover -s bench/serving -p 'test_q4_stalls.py'
```

Each invocation reads one arm. Keep the three files from that arm together.

| File | Evidence |
| --- | --- |
| `<arm>_mix.txt` | Four v3.0.523 trials or twelve diagnostic trials in probe order, followed by `MIX_OK`. Each has main, background, long prefill and short interactive clients. A partial or inconsistent client capture fails the command. |
| `<arm>_mix_requests.jsonl` | Optional version 1 request log. One warmup and four completed workers per trial, matched by boot, request ID, priority class and budget. |
| `<arm>_server.log` | Optional diagnostic `TRACE` and `EMIT` lines. Pass `--same-clock` only after confirming a shared, stable Unix clock for the client and server. The original v3.0.523 client has no wall-clock anchors. |

`summary` reports each role separately. `worst_gap_p95_ms` uses one longest
nonempty-text gap per request and nearest-rank P95. `silence_max_ms` also
includes the initial wait. `by_skew` splits short requests by planned start
offset. These small samples describe the captured arm only.

For each `late_interactive` trial, `windows[].after_text` is 0 for the initial
wait, 1 for the first gap, and the first occurrence of the longest gap when
different. Later endpoints use cumulative client gaps. With `trace=matched`,
`prefill_us` gives the intersection with each role's **host** prefill turns.
The windows are disjoint. A turn spanning two windows appears once in
`prefill_turns`, with offsets relative to the first client text. Its `rows`
cover the whole turn, correcting for prefixes restored inside `prepare`.
The interval covers preparation, execution and possible first send.
Overlap alone cannot establish blocking or GPU busy time.

Missing evidence, conflicting clocks, same-length peers or overlapping turns
leave `prefill_us` null and the window entirely in `unknown_us`. Inspect
`worker` and each trial's `trace` before using server timing. A successful
command alone establishes only the client summary. The files have no shared
run identifier, so verify their provenance independently.

`queued_to_worker_end_us` spans two request-relative markers, including work.
`worker_start_to_first_send_us` requires an explicit scope in the worker log.
`emit_to_first_text_us` runs from the diagnostic marker after a channel send to
the first nonempty client text. These intervals overlap. Never add them.
The worker records a final committed position. Exact queue wait, commit time,
device completion and SSE write time remain unmeasured. Keep all raw logs on
the source host.
