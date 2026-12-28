# Qwen4 settings before device startup

Use the same executable, working directory, environment and serving arguments
as the planned run. Choose one export mode. Options may precede or follow
the checkpoint directory. Put export options before the `--` delimiter.
For a value starting with `--`, use `--flag=--value` in either export mode.

~~~sh
astral serve-qwen4 "$MODEL" --draft "$DRAFT" --preset qwen4-rtx4090@1 \
  --ctx 206848 --print-settings
~~~

`--print-settings` emits one UTF-8 JSON line on stdout and exits before
opening the tokenizer, initializing CUDA or listening. Pre-existing file
settings still need to pass the normal existence checks. The preview can
populate the plan's expected settings digest and startup string.

For an authorized measurement, append `--settings-out "$SETTINGS"` to the
actual server command **in place of** `--print-settings`. This starts the
server. Choose a fresh, dedicated path per block. The CLI creates the file
exclusively before loading the tokenizer and aborts on a write error. The two
modes use the same serialization, including the trailing newline. Keep the
original bytes for `check_experiment.py observe --settings "$SETTINGS"`.
The `startup` field matches the expected log line after the `astral: ` prefix.
Collect the actual log and boot trace separately. A file may exist even if
loading subsequently fails. Never use a preview as a block observation.

## Reading `astral.qwen4.settings.v1`

- `stage=pre_device` covers the resolved preset version, CLI `ctx`, `tmax`,
  `queue`, and intent to use a draft or loop. A loop with null `passes`
  defers to checkpoint metadata. Use `--no-draft` for a plain run and remove
  incompatible preset settings such as `ASTRAL_Q4_LOOKUP`.
- `settings` records the values visible through the settings reader. A null
  entry clears a preset value. Missing names have no resolved value. Reader
  defaults and model-dependent choices are outside this snapshot.
- Flags, numbers and enumerated choices are strings. Presence-only switches
  use `"1"`. Files use `"<file>"`. Text uses `"<empty>"` or `"<redacted>"`
  except for known dense group names and numeric draft row counts. Changing
  a request-log path alone preserves the bytes. Checkpoint paths, listener
  options, advertised names and credentials are excluded. Ordinary server
  diagnostics remain local and may include paths.
- Equal bytes establish equality only of this projection. Check the actual
  executable, model, overlay, experts, vocabulary, tokenizer, draft and other
  assets independently with the run receipt and manifests. Compare any
  behavior-affecting redacted values privately. If those checks are missing,
  leave the group unverified. Actual capacity, graph capture, sampling,
  caching and draft attachment require runtime evidence.

The CLI tests use subprocesses and an empty checkpoint. The file-mode test
stops at a missing tokenizer before creating an engine.

~~~sh
cargo test -p astral-cli --test qwen4_settings
cargo test -p astral-cli --bin astral
cargo test -p astral-core settings::tests
~~~
