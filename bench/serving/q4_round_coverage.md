# Qwen4 verification coverage

Run on the machine holding a complete version 1 request trace. Take the expected request count from the workload manifest, independently of the log. Keep the original file on that machine.

```sh
python3 -IB bench/serving/q4_round_coverage.py "$TRACE" --expected-requests 776
python3 -IB -m unittest discover -s bench/serving -p test_q4_round_coverage.py
```

The reader pairs queue and end events by boot and request, counts errors, cancellations and empty work separately, and requires every recorded prompt to have an end. Incomplete logs, unknown modes and inconsistent counts fail without printing source lines. A consistent count alone cannot establish workload identity or token equality. Use the experiment identity and output gates separately.

## Interpreting a result

* Read `spec` and `spec-sampled` separately. Only speculative sessions with their lead completed can merge. Plain decode steps are absent from the verification count.
* A merged member round is one request's recorded participation in a verify. The same launch may count for several members. A positive `spec.merged_member_rounds` identifies a workload worth checking for merged GPU argmax if GPU greedy is enabled. It cannot tell how many launches had several nonempty members, whether a candidate was enabled, or how much time it saved. Cancellations and invalid targets may hide work.
* `merged_unknown_rounds` covers requests without the merged counter. It gives no evidence of zero merges. `left_out_drafts` counts proposals excluded before verification, from the reported merged counters only. A request may mix merged and solo rounds. The log does not label each round with a batch ID.
* `accepted_drafts` includes all completed requests of the mode. Only rounds with a log contribute to `verified_drafts`, `logged_accepted_drafts`, `kept_drafts`, `trimmed_drafts`, and `anchor_rows`. Verify input rows equal anchors plus verified drafts. Committed step rows equal anchors plus kept drafts. Neither measures visible output tokens. A terminal or budget boundary may reduce the number kept even after judging a longer accepted prefix.
* Within each proposal source and verified width, position counts are conditional. A row contributes to the next position only after the current draft was accepted. A rejection leaves later positions unobserved. Width zero has no draft positions. The terminal round, gaps, trimmed prefixes, and entire requests with forced thinking closure are excluded from this estimate. Compare `continuous` against the total before interpreting a small bucket. Width and source depend on the scheduling and draft policies. These observations cannot predict a different width's causal benefit.

The per-mode JSON contains aggregate counters and width groups only. Even a complete log cannot reconstruct unique batches or their elapsed time by summing member times. See [the request writer](../../crates/api/src/qwen4engine.rs), [round format](../../crates/api/src/qwen4engine/stats.rs) and [merge accounting](../../crates/api/src/qwen4engine/turns.rs).
