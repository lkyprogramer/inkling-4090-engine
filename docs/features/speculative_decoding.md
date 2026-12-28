# Speculative Decoding

> **Language / 语言:** **English** · [简体中文](speculative_decoding.zh-CN.md)

Astral accelerates both **Qwen4-35B-A3B** (`astral serve-qwen4`, with the DFlash2 block-diffusion draft and prompt lookup) and **Inkling 2 Mini** (`astral serve`, with DSpark `mtp.safetensors` or DFlash2). In both engines, every drafted token is verified by the target model: greedy decoding is token-for-token identical to plain decoding, and sampled decoding preserves the exact target distribution via residual resampling (`min(1, p/q)`).

---

## Qwen4-35B-A3B (`serve-qwen4`, Preset `qwen4-rtx4090@1`)

![Zero-Snapshot Lazy Recurrent Commit and Multi-Conversation Merged Verify](../assets/diagrams/qwen4_lazy_merged_verify.svg)

Qwen4 combines 30 in-place recurrent Gated DeltaNet (`GDN`) layers, 10 indexed sparse-attention (`QSA`) layers, and a Layer-2 `PLE` short-convolution n-gram table. Making speculative decoding fast and lossless across `206,848` tokens and multiple concurrent sessions relies on five mechanisms (details in the [RTX 4090 Architecture Report](../design/rtx4090-architecture-and-systems-report.md#5-zero-snapshot-lazy-speculative-decoding-and-multi-conversation-merged-verify)):

1. **Zero-snapshot `Lazy` recurrent commit (`ASTRAL_Q4_LAZY=1`):** verifying `7` drafts would normally mutate `~104 MiB` of GDN and PLE state in place, requiring a `61`-buffer snapshot before every round and a rollback/re-run on partial rejection. `Lazy` never overwrites live recurrent state with speculative rows: round `n` records its prepared GDN/PLE inputs in a two-slot ring (`LazyRec[2]`), `O(1)` commit notes the accepted slice `Unmade { nth, k0, k }` (`0` bytes copied on rejection), and round `n + 1` folds those accepted rows into the state before evaluating its own rows. Outputs are **bit-identical** to `CommitMode::StateOnly`.
2. **Multi-conversation merged verify (`ASTRAL_Q4_MERGE=8`):** because `200K` verify latency grows gently up to `8` rows (`4.85 ms` for `1` row vs `8.10 ms` for `8` rows of `1` session, jumping to `22.3–23.2 ms` above `8` rows), kernels address session buffers through a per-launch base-offset table `tab`. One captured CUDA graph merges up to `8` rows across `1–4` active VMM `StateSlot`s (`8.34 ms` for `2 × 4` rows, `8.52 ms` for `4 × 2` rows), lifting an interactive main session from `0.65 / 0.64 / 0.63×` solo speed (turn-by-turn) to **`0.91 / 0.81 / 0.82×`** alongside `1 / 2 / 3` background sessions.
3. **6-bit tensor-core DFlash2 + 64K frequency head (`0.70 ms` proposal):** DFlash2 weights and its `65,536` most frequent multilingual LM-head rows run in `6 bits` on tensor cores (`ASTRAL_Q4_DRAFT=q6`, `DRAFT_ATTN_TC=1`, `DRAFT_FUSE=1`, `DRAFT_PAR=1`), cutting proposal latency from `1.58 → 1.05 → 0.70 ms` with `3.648 → 3.646` tokens/round parity. Drafts truncate where the greedy top-1 probability drops below `ASTRAL_Q4_DRAFT_FLOOR=0.35`. The target's remaining `182,751` LM-head rows use `NVFP4` tensor cores (`ASTRAL_Q4_HEAD=hybrid`).
4. **Sampled draft + GPU parallel `top_k` selection (`ASTRAL_Q4_DRAFT_TEMP=0.7`, `SAMPLE_SEL=1`):** for sampled requests, the draft samples from its top-16 candidates at `0.7 × temperature` (still truncating on the top-1 probability so acceptance stays unbiased), while 64 GPU blocks per verify row compute the exact `top_k` logit threshold and pack surviving candidates in one sync (`7.990 → 7.825 ms/round`, `−2.07%`, bit-identical).
5. **Prompt n-gram lookup (`ASTRAL_Q4_LOOKUP=8`):** proposes exact n-gram continuations from the prompt (`0.1 µs/round` after a one-time `4.9 ms` `200K` table build) before falling back to DFlash2 (`+3.8%` equal-output wall-clock speedup on long-context agent tasks).
6. **Width-invariant summation order:** every target matrix uses identical GEMV reduction order across `T = 1..8` so a `~1e-7` rounding shift cannot cascade across `40` layers into divergent Layer-39 `QSA` sparse block selections.

---

### Experimental merged greedy readback

`ASTRAL_Q4_MERGE_GREEDY_AHEAD=1` requires `ASTRAL_Q4_MERGE` and defaults to off. In a merged verify with at least two active members and one or more greedy requests, GPU argmax and the pinned copy run on the verify stream after any queued sampling selection, outside graph capture. All rows keep their share order. The worker waits once for verification and these choices. Separate sampling transfers can still require additional waits. Single requests, fully sampled batches and `ASTRAL_GPU_GREEDY=0` keep their usual paths.

Before enabling this on a device, compare the same build with the flag off and on in A B B A order. Keep the prompts, seeds, share order and verified rows identical. Include 2, 4, 6 and 8 rows, empty update-only shares, mixed sampling and greedy requests in both orders, rejection and full acceptance. Check eager execution, graph replay and capture fallback, with `ASTRAL_Q4_CAND_AHEAD` off and on. Compare choices, sampled tokens, accepted lengths, commit positions and the next round bit for bit. Include single-request, CPU greedy and all-sampled controls.

Use a CUDA timeline to count eligible verifies, argmax sequences, copies and stream waits. Expect one choice copy and one fewer wait per eligible verify. Check the separate candidate overflow copy and full-logits fallback. On enqueue or wait failure, verify that no choices are consumed and reset affected states before retrying. Report the measured host gap and round time weighted by eligible traffic. Fully sampled traffic offers no gain here.

---

## Inkling 2 Mini (`serve`, DSpark & DFlash2)

## How it works

- **The draft** is a 3-layer dense transformer.
  - Each target token leaves four hidden states: the residual stream entering layer visits 5, 23 and 41, plus the final-norm output.
  - Every draft layer mixes them and projects them into its own K/V cache.
  - A draft step runs one 8-token block (the last accepted token, then 7 mask tokens) bidirectionally over that cache.
  - A recurrent Markov head turns the mask outputs into drafted tokens, left to right.
- **A round** verifies the anchor and *k* drafts in one batched target pass. It accepts the matching prefix plus the target's own next token, and rolls the model's short-convolution states back to the accepted prefix. Then it extends the draft's cache and drafts the next block.
- **Each round is one CUDA graph,** covering verification, acceptance, rollback and drafting. The host only reads back the new tokens.

## Adaptive draft length

The draft can propose up to 7 tokens per round, but verifying more drafts costs more per round, and acceptance varies with the text. Astral picks *k* every round:

- after a round that accepted every draft, it verifies one more draft next time;
- after an early rejection, it verifies one fewer;
- it stays between `ASTRAL_SPEC_KMIN` (default 2) and the server's `--k` (default 6).

A round verifying *k* drafts only drafts the *k* + 1 tokens the next round can use.

On a 16-prompt benchmark, adaptive length reached 241.2 tok/s against 234.6 tok/s for a fixed *k* = 3.

### Chance window (DFlash2 greedy requests from position 32,768, default)

The DFlash2 selector gives each draft a chance: the softmax of its 16 candidate scores at the pick. With the chance policy (the default with the DFlash2 draft for greedy requests that decode from position `ASTRAL_SPEC_CHANCE_FROM` = 32,768 on; `ASTRAL_SPEC_POLICY=burst` restores the burst rule everywhere), a greedy request drafts all 7 tokens every round. The next round then verifies the longest prefix of those drafts whose chances multiply to at least `tau` (default 0.65), and always at least one draft. Sampled requests and the DSpark draft keep the burst rule.

T55 estimated this rule offline from round logs at 5 context lengths, from short prompts to 200K. Against the measured burst rule, it gained 7.7% at worst and 9.3% on average, in-sample.

## Sampled requests (DFlash2 C1K)

A sampled request (temperature > 0) draws each token as `argmax(logits / T + g)`, where the Gumbel noise `g` comes from Philox keyed by the seed, the position and the token id. The output depends only on the logits, the seed and the position, so speculation never changes it.

With the DFlash2 draft, the candidate selector samples each draft from its 16 candidates at temperature `rho * T`, using the same noise the target will use at that position (C1K). When the draft and the target distributions are close, they now pick the same token more often than a greedy draft would. Greedy requests keep the greedy selector.

T54 measured this offline on 18 prompt groups and 3 sampling settings, with `rho` chosen by cross-fitting:

- the first-draft match rose from 0.704 to 0.755;
- every group improved;
- tool-call JSON matched slightly less often, on a small sample of rounds.

## Tuning

| Variable | Default | Effect |
|---|---|---|
| `ASTRAL_SPEC_FIXED=1` | off | Verify exactly `--k` drafts every round |
| `ASTRAL_SPEC_KMIN` | `2` | Fewest drafts the adaptive policy verifies |
| `ASTRAL_SPEC_POLICY=burst` | chance window for DFlash2 greedy requests, burst rule otherwise | Burst rule for every request (the chance window verifies the draft prefix whose selector chances multiply to at least `ASTRAL_SPEC_TAU`) |
| `ASTRAL_SPEC_TAU` | `0.65` | Chance-window threshold |
| `ASTRAL_SPEC_CHANCE_FROM` | `32768` | First decode position that takes the chance window (0: every greedy DFlash2 request) |
| `ASTRAL_SPEC_POLICY=model` | burst rule | Pick *k* from per-position acceptance rates and measured round times instead |
| `ASTRAL_SPEC_GROW`, `ASTRAL_SPEC_SHRINK` | `1`, `dec` | Burst-rule step sizes (`dec`, `jump`, `half`) |
| `ASTRAL_DRAFT_HEAD_FP4=1` | off | NVFP4 copy of the LM head for the draft's base logits |
| `ASTRAL_DRAFT_KV_F32=1` | off (f16) | Draft K/V stored as f32 (twice the draft cache). The f16 default changes the drafts in rounding only: identical generated tokens, rounds and acceptance at 16K and 100K |
| `ASTRAL_DRAFT_KV_FULL=1` | off | Keep every position for the draft's sliding-window layers too (by default they keep a ring of `max(window + block, tmax)` rows; the drafts are bit-identical either way) |
| `ASTRAL_DF2_C1K=<rho>` | `0.75` | DFlash2 draft temperature for sampled requests, as a multiple of the request's; `0` keeps the greedy selector |
| `ASTRAL_SPEC_LOG=<file>` | off | Append one JSON line per round: position, drafts verified, accepted, wall ms |

## Correctness

Verification uses batched kernels, which differ from one-token decoding by up to about one logit. `astral spec-generate` reruns plain decoding along the speculative output and reports every position where the speculative token is not plain decoding's top choice.

On 32 benchmark prompts with the default settings, mismatches occur only at near-ties, where the logit gap is at most 0.95.
