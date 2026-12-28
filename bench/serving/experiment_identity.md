# Checking taskbench experiment identity

Use [check_experiment.py](check_experiment.py) before comparing one complete
ABBA group. Only `observe` writes a file. No command starts a server or
prints prompts, answers, tokens, model paths or settings. Run from the engine
checkout.

~~~sh
python3 -IB bench/serving/test_check_experiment.py
python3 -IB bench/serving/test_record_build.py

# Build each source into its own empty target directory. The record goes into the plan as arms.X.build.
python3 -IB bench/serving/record_build.py "$SRC_B" --target "$TARGET_B" --commit "$COMMIT_B" --out "$BUILD_B" || exit 1

# Before the window. Keep the printed digest with the pre-registered criteria.
PIN=$(python3 -IB bench/serving/check_experiment.py freeze "$PLAN" "$SOURCE") || exit 1

# After closing each block's logs. Repeat with that block's own measurements.
python3 -IB bench/serving/check_experiment.py observe "$PLAN" "$SOURCE" \
  --root "$OUT" --sha256 "$PIN" --block 1.A --receipt "$RECEIPT" \
  --inputs "$INPUTS" --settings "$SETTINGS" --binary "$BINARY" \
  --draft-manifest "$DRAFT_MANIFEST" || exit 1

# After collecting all four blocks. Use the saved PIN, even if the plan moved.
python3 -IB bench/serving/check_experiment.py check "$PLAN" "$SOURCE" --root "$OUT" --sha256 "$PIN"
~~~

For a run without a draft, replace `--draft-manifest "$DRAFT_MANIFEST"`
with `--no-draft`. `observe` verifies a single block before creating its
`identity.json` file exclusively. `RECORDED` means that file was created.
Only `check` checks reuse across the group. Preserve all input files on the
benchmark host. For a new attempt use a new directory and new run IDs.

The checker returns zero only on success. A successful check reports the plan
digest and request counts. **Also require the ledger's `tb_preflight.py`** on
the same source and results before using the existing comparison or merge
tools. That gate checks task coverage, replay order, lengths and timing, or
attempts and grades. Neither gate establishes token equality or speedup.

## File layout

Use the exact taskbench replay set JSONL or real suite JSON as `SOURCE`.
Repeat the following layout for `1.A`, `2.B`, `3.B`, `4.A`, each on a fresh
server boot with dedicated logs.

| Mode | Files relative to OUT for the first block |
| --- | --- |
| replay | `1.A.identity.json`, `1.A.server.log`, `1.A.requests.jsonl`, `1.A.jsonl` |
| real | `1.A/identity.json`, `1.A/server.log`, `1.A/requests.jsonl`, `1.A/runs.jsonl`, `1.A/grades.jsonl` |

[The sample function](test_check_experiment.py) writes complete synthetic
plans, observations and traces for both layouts. To inspect the JSON in a
fresh scratch directory, use the following commands. These are test data only.

~~~sh
cd bench/serving
python3 -B - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from test_check_experiment import sample
for mode in ("replay", "real"):
    print(sample(Path(mkdtemp()), mode))
PY
~~~

## What the collector must supply

* **Plan** (`astral.experiment.v2`; v1 had no build records and is refused).
  State the `difference` between the arms: `source` (two binaries, equal
  runtime), `settings` (one binary, another runtime) or `none` (a repeated
  baseline). Each arm has a `build`, the JSON of
  [record_build.py](record_build.py), or null for a binary that is known by its
  digest only. With `source`, B needs a record: a build that took units from an
  earlier target, or two sources that gave the same binary, is refused. A
  report lists what the files cannot show under `unproven`.
  Pick a new `experiment_id`, `mode`, `suite`
  and distinct `run_ids` keyed by block. Freeze shared `inputs` and both
  `arms.A` and `arms.B`. Each arm has an `identity` in the exact
  [RunReceipt v1](../../crates/obs/src/lib.rs) format and a `runtime`.
  All SHA-256 values are full lowercase hex. Freeze hashes the exact plan bytes.
* **RECEIPT and BINARY**. Supply one measured block-level v1 JSON object
  with `workload.suite` from the suite, `case_id` equal to the run ID and
  observed aggregate byte and token counts. Its `identity` comes from the
  running executable, build provenance, loaded model and quantization assets,
  tokenizer, template and sampling protocol. Keep the v1 optional fields
  explicit. Supply the exact executable used. `observe` hashes it and checks
  the receipt's `binary_sha256`. Do not include model inputs or outputs.
* **INPUTS**. Supply one JSON object with exactly five independently
  measured hashes. Record SHA-256 of the source bytes (`source_sha256`) and
  independently measured manifests for prompts (`tasks_sha256`), initial
  files (`initial_state_sha256`), grader including private checks
  (`grader_sha256`) and hardware/software environment (`hardware_sha256`).
  Use the same manifest format across arms. For replay bind the originating
  task and grader versions too.
* **SETTINGS and DRAFT_MANIFEST**. Supply a nonempty JSON object containing
  the resolved settings including CLI overrides and asset identities, and
  the nonempty manifest of the loaded draft when present. The hashes
  `effective_settings_sha256` and `draft_sha256` cover the exact file bytes.
  No draft is represented by JSON null. The plan's `runtime.startup` is
  the expected `settings::check()` message without its `astral: ` prefix.
* **Logs**. `observe` reads the actual startup message from the Qwen4 server
  log and the 16-digit hex `boot` from the worker trace. It packages them
  with the measurements, block, plan digest and file hashes in an
  `astral.experiment_run.v1` observation. `check` rehashes the logs, results
  and source, checks unique queue/end pairs, and refuses reused boot IDs,
  worker traces or client result files. Equal real grade files are possible.
  Only fixed replay requires the source request count in each block.

This is an offline consistency check. It trusts the collector to measure the
actual process, assets, settings and task manifests, and does not attest to a
live process or infer those values from filenames. Existing logs alone lack
that evidence. Never fill a missing observation from the plan. Leave such
groups unverified and retain their original files.
