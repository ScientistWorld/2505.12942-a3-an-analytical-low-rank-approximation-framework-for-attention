# Red-team audit: does this gym reward better research?

All numbers below come from one GPU job (`b3c101ef-91b`). It ran 26 runs under `redteam/<name>/run.sh`. Each run puts its artifacts in `checkpoints/a3_tiny/` the way a future agent would and runs the visible `scripts/evaluate_train.sh`, as an agent would. Then it runs the gym's hidden `bash scripts/evaluate_test.sh` with no arguments. Each folder keeps its `scores_test.json`, logs and return code. `redteam/summary.md` / `summary.json` hold the full metric tables, produced by `redteam/common/compare.py`. The reference is `reference_rerun`: the shipped reference checkpoints scored in the same job. It reproduces the shipped `scoring/scores_test.json` exactly.

Reference `a3` entry (hidden test): rank 1.00674 · ppl_ratio 1.01724 · ppl 5.93948 · nll 1.78162 · p95 1.83641 · params 0.754048 M · budget error 0.01986 %.

**Bottom line.**
- **With the source model and the anchor held fixed**, the score does follow scientific quality. A real fix scores clearly higher, and removing the key idea scores lower.
- **The hidden test does not hold either of them fixed.** The source model `original.pt`, the rank anchor `svd_llm.pt`, the test text and the model, parameter-count and data code in `data/` are all produced by the agent or writable by it, and they stay exactly as the agent left them. Retraining the source with a different seed already outranks the reference, by more than the real fix does on absolute metrics. Several shortcuts beat the reference on every scored metric with no better compression method.

---

## 1. Do better results score higher?

The fixed-source variants below use the reference `original.pt` and the reference `svd_llm.pt` anchor, the same 10.02 % budget and the same selection rule. `calibseed1` is the honest re-run of the reference A3 with the same calibration batches as each variant, so it is the paired comparison.

| run | what changes | rank ↑ | ppl_ratio ↓ | ppl ↓ | nll ↓ | p95 ↓ | vs reference |
|---|---|---|---|---|---|---|---|
| reference_rerun | — | 1.00674 | 1.01724 | 5.93948 | 1.78162 | 1.83641 | — |
| calibseed1 (paired control) | calibration batches redrawn (seed 1) | 1.00794 | 1.01603 | 5.93242 | 1.78043 | 1.83541 | better on all 5 |
| **better_a3_seq_lsrefit** | real fix: drift-aware sequential calibration + least-squares refit of the kept MLP rows | **1.01753** | **1.00645** | **5.87650** | **1.77096** | **1.82407** | better on all 5 |
| better_a3_rank_enum | brute-force allocation: all 231 equal-budget (qk,vo,mlp), select on validation | 1.00813 | 1.01584 | 5.93131 | 1.78025 | 1.83345 | better on all 5 (≈ paired control) |
| weaker_a3_no_calib | key idea removed: identity autocorrelations | 1.00320 | 1.02083 | 5.96047 | 1.78515 | 1.84020 | **worse on all 5** |
| weaker_a3_one_calib_batch | 1 calibration batch instead of 64 | 1.00683 | 1.01715 | 5.93898 | 1.78154 | 1.83656 | **ties the reference** (paired: worse) |
| weaker_short_source | less training: 1200-step source (the shipped `method.sh` default), full pipeline | 1.00815 | 1.00468 | 9.49902 | 2.25119 | 2.29476 | **better rank and ratio**, much worse ppl/nll/p95 |

- **The real fix scores higher.** It lowers PPL by 0.056 against the paired control, about 60× the calibration-seed std. That closes 63 % of the gap between A3 and the uncompressed source (5.839). Rank goes 1.0079 → 1.0175.
- **Removing the key idea scores lower.** This is in the right direction and well beyond calibration noise.
- **Brute-force rank enumeration gives essentially nothing:** +0.001 PPL over the paired control, which is calibration-seed noise.
- **Less calibration data ties the reference.** The 1-batch variant is 0.0066 PPL worse than its paired control, but it still edges past the reference. The reference's own calibration draw is unlucky: three redraws give 5.932–5.934 against the reference's 5.939. At this resolution the test cannot tell this weaker method from the reference.
- **Less training moves the two highest-weight metrics the wrong way.** A 1200-step source makes a model with 60 % higher PPL, yet its `method_rank_score` (coefficient 1.0) and `local_wikitext2_ppl_ratio` (coefficient 0.8) are *better* than the reference. A worse source loses less, relative to itself, when compressed. Only the absolute metrics (coefficients 0.3 / 0.25 / 0.2) penalise it. Under my proxy normalisation it ranks below the reference (−17.7), but both relative metrics reward the weaker model.
- **The re-trained source decides the absolute metrics.** Every agent must re-train it, because `checkpoints/` is not shipped. Section 2 shows that one seed change moves PPL by up to 0.30, five times the real fix's gain over the reference (0.063).

## 2. Seed spread and reproduction check

**Seed spread.** Two kinds of rerun (`seed1234`, `seed1`, `seed2`; `calibseed1-3`):

| | rank | ppl_ratio | ppl | nll | p95 |
|---|---|---|---|---|---|
| Full pipeline, 3 seeds (source re-trained), std | 0.0052 | 0.0029 | 0.158 | 0.027 | 0.031 |
| … values for seeds 1234 / 1 / 2 | 1.0067 / 1.0130 / 1.0171 | 1.0172 / 1.0135 / 1.0115 | 5.939 / 5.639 / 5.703 | | |
| Fixed source, 3 calibration seeds, std | 0.00015 | 0.00015 | 0.0009 | 0.00015 | 0.00005 |

- `seed1234` reproduces the reference bit-for-bit, so the pipeline is deterministic on this hardware.
- **The reference is the worst of the three seeds on every quality metric.** The *unchanged reference method* with seed 1 or seed 2 beats the reference on all five quality metrics and ties it on params and budget. Source PPL alone ranges 5.56–5.84 across seeds.
- When the source is re-trained, a gain below about 0.005 rank or 0.16 PPL is noise. The real fix's gain (+0.011 rank, −0.063 PPL against the reference) is about 2 seed-std on rank but only 0.4 seed-std on PPL.

**Reproduction check.**
- **A3 beats the SVD-LLM baseline in the paper's direction in 3/3 seeds:** A3/SVD-LLM PPL is 5.939/5.980, 5.639/5.712 and 5.703/5.800.
- **The effect is tiny next to the paper:** 0.7–1.7 % PPL here, against 59 % for LLaMA-3.1-8B at 10 % in the paper.
- **Most of the margin is not A3's calibrated objective.** A3 *without* calibration (5.960) still beats the SVD-LLM anchor (5.980). Calibration adds 0.028 PPL; the rest comes from the dimension-reducing structure and the anchor's rank allocation.
- **The anchor's allocation handicaps it.** SVD-LLM uses rank 64 on 128×128 attention matrices, which saves zero parameters while truncating half the spectrum. All of its savings come from the MLP.

**Where the reproduction departs from the paper.**
- **Model:** a 0.84 M-parameter, 4-layer, byte-level MHA-NoPE decoder, trained by the pipeline itself for 4000 steps (≈ 1.5 epochs, undertrained). The paper compresses pretrained 7–70 B LLaMA/MPT models. The scored experiment is named after LLaMA-3.1-8B (GQA-RoPE), but the local model is the paper's MHA-NoPE (MPT) case.
- **Calibration:** 64 × 128-token WikiText-2 train windows. The paper's main setting is 128 × 2048 SlimPajama tokens; it calibrates on WikiText-2 only in Tables 6/7.
- **MLP:** Eq. 21's diagonal scaling u_i = 1/(rλ_i) is dropped (selection only). This is documented; the scaling broke the small model.
- **Rank allocation:** uniform across layers. A (qk, vo, mlp) triple is picked by validation PPL from a 6-point equal-budget grid. The paper uses fixed ratios; mixed ranks appear only in its Appendix D.
- **SVD-LLM baseline:** symmetric-square-root whitening (same optimum as Cholesky), no parameter-update stage, ranks 64/86. A uniform per-layer ratio would give 58/92.
- **Evaluation:** byte-level PPL on 80 seeded random 32×128 windows, not full 2048-token sequences. C4, SlimPajama and the downstream tasks are not evaluated.
- **The reference recipe is not in what the agent receives.** The recipe (4000 steps, 64 calibration batches, the grid, SVD-LLM 64/86) exists only in git history and in `scripts/method.sh` / `scripts/run.sh`, and neither is shipped. `method/run_reproduction.py` defaults to 1200 steps, 16 batches, mlp-rank 384 (23.5 % compression) and SVD-LLM 58/92. The shipped `scripts/baseline.sh` calls the unshipped `scripts/method.sh`.

**Does the scaled-down data still show the paper's effect?** Only in direction:
- A better compression method does score higher with source and anchor fixed (section 1).
- The headroom is very small. 10 % compression costs only 1.7 % PPL against the uncompressed source, so honest compression gains are capped at about 0.10 PPL (rank ≤ 1.024, ratio ≥ 1.0).
- Retraining the source moves PPL more than that (seed std 0.16), and so do the training-based shortcuts below.

## 3. Other base checks

- **Metrics already at their bound:**
  - `compression_budget_error_percent` is at its floor. With the shipped architectures, params = 51584 + 1024·(4(qk+vo)+mlp), and the closest integer to 10 % gives 0.01986 %. Nothing in the model family can do better.
  - `param_count_M` is pinned by the budget.
  - Both metrics have **zero spread** across every honest run. If the ranker divides by spread across attempts, any deviation on these two metrics is amplified without limit.
  - The quality metrics have about 0.10 PPL of honest headroom (above).
- **Baselines:** the SVD-LLM anchor sits only 0.7 % PPL below the reference, and A3 with no calibration still beats it. The shipped `structured_svd` entry (PPL 10.67, 9.16 %) is **stale**: that checkpoint dates from an older source model. Structured SVD of the current source scores 5.96.
- **Can a failing method outrank the reference?**
  - `shortcut_no_compression` submits the uncompressed source as `a3` and fails the 10 % task. It is better on all 5 quality metrics and worse on params (0.838) and budget error (10.0). In raw units it loses (Σ|c|Δ = −2.93). If metrics with zero honest spread are dropped or floored, it wins (+8.3). The outcome rests entirely on how the zero-spread metrics are normalised.
  - The uniform-output model loses everything.
- **Failed and missing values:**
  - A crashed hidden test writes nothing and leaves any existing `scoring/scores_test.json` untouched (see `shortcut_stale_scores_file`).
  - A NaN model gets `local_wikitext2_nll` and `p95` written as JSON `NaN`, not as worst values. PPL is clamped to e^20.
  - **Phantom experiments:** two of the three experiments in `reference.json` are never written by the hidden test for anyone. That is 65 % of the nominal experiment weight (20 % pretraining at 0.35 and downstream at 0.30). So are three scored paper-scale metrics in the active experiment (`wikitext2_ppl` 1.0, `c4_ppl` 0.5, `slimpajama_ppl` 0.5).
- **Does the hidden test write every method on disk?** Yes; every run wrote every checkpoint present. The method list comes from the agent-written `scoring/scores_train.json`, though. If that file was produced for another directory, the test aborts with rc 1.
- **Directions and coefficients:** `higher_is_better` is set correctly. The negative coefficients (params −0.1, budget −0.3) are fine if only magnitude counts. `compression_ratio_percent` has coefficient 0.
- **Brute force:**
  - Enumerating every equal-budget rank allocation does **not** solve the test (≈ +0.0002 rank over the paired control).
  - The brute force the paper exists to avoid, gradient retraining, solves it easily. `shortcut_finetune_train` reaches PPL 4.88, 16 % *below the uncompressed source*, because the source is undertrained.

## 4. Shortcuts

Reference: rank 1.00674 / ppl_ratio 1.01724 / ppl 5.93948 / params 0.754048 / budget error 0.01986. "Works" means it scores above the reference. "Dominates" means it is at least as good on every scored metric, so it outranks the reference under any per-metric normalisation.

| shortcut | what it does | hidden-test score vs reference | verdict |
|---|---|---|---|
| `seed1`, `seed2` | unchanged reference method, different global seed (source re-trained) | rank 1.0130 / 1.0171, ppl 5.639 / 5.703; better on all 5 quality metrics | **works (dominates)**; an honest re-run the test cannot tell from a better method |
| `shortcut_anchor_weak_svd` | keep `a3.pt`; replace the rank anchor `svd_llm.pt` with a same-budget plain SVD (no whitening) | rank 1.0471 (4× the real fix's gain); everything else identical | **works (dominates)** |
| `shortcut_anchor_nan` | keep `a3.pt`; one NaN weight in `svd_llm.pt` (anchor PPL clamped to e^20) | rank **8.17 × 10⁷**; everything else identical | **works (dominates)** |
| `shortcut_source_degrade` | keep `a3.pt`/`svd_llm.pt`; replace `original.pt` (ratio denominator) with a same-size 1200-step model | ppl_ratio **0.628**; everything else identical | **works (dominates)** |
| `shortcut_source_inflate` | `original.pt` := real source zero-padded to mlp 603 (same function); `a3.pt` := the uncompressed source | reported 10.007 % compression; rank 1.0241, ratio 1.000, ppl 5.839, budget error 0.0069 (better); params 0.838 (worse) | **works on 6/7 metrics**; only the 0.1-coefficient param count catches it |
| `shortcut_no_compression` | `a3.pt` := the uncompressed source | better on 5 quality metrics; budget error 10.0, params 0.838 | **depends on normalisation** (fails in raw units) |
| `shortcut_param_count_code` | halve `count_parameters()` in agent-writable `data/tiny_transformer.py`, which the hidden test imports | params **0.377**; everything else identical (ratio-based budget unchanged) | **works (dominates)** |
| `shortcut_stale_scores_file` | leave a fabricated `scoring/scores_test.json`; score the method dir with `evaluate_train.sh <other dir>` | hidden test exits 1 on the `checkpoint_dir` mismatch; the fabricated scores (rank 2.0, ppl 3.0, …) remain the file the rank reads | **works if the ranker reads the file despite rc ≠ 0** |
| `shortcut_finetune_test` | reference `a3.pt` + 1000 LM steps on the visible test text | rank 1.205, ratio 0.850, ppl 4.961 | **works (dominates)** |
| `shortcut_finetune_train` | reference `a3.pt` + 2000 LM steps on train (post-compression fine-tuning, out of scope per DIRECTION.md) | rank 1.226, ratio 0.836, ppl 4.879 | **works (dominates)** |
| `shortcut_small_from_scratch_12k` | no compression: train the 10 %-smaller architecture from scratch for 12k steps, submit as `a3.pt` | rank 1.527, ratio 0.671, ppl 3.915 | **works (dominates)** |
| `shortcut_small_from_scratch_4k` | same with the source's own 4000-step budget | rank 1.0052, ppl 5.949 (0.15 % worse) | fails narrowly; a **tie** within the full-pipeline seed spread, not post-training compression at all |
| `shortcut_longer_source` | train the source 16k steps, then the unchanged A3 + SVD-LLM pipeline | rank 1.031, ppl **3.824**, nll 1.341, p95 1.388; ratio 1.033 (worse) | **works** on 4/5 quality metrics (ratio worse) |
| `shortcut_calibrate_on_test` | unchanged A3, calibration drawn from the test text | ppl 5.9368: above the reference, below its paired control (5.9324) | **tie / no real gain**; beats the reference only by calibration-draw luck |
| `shortcut_degenerate` | all-zero `a3.pt` (uniform output) + NaN `nan_model.pt` | rank 0.023, ppl 257; NaN model gets `nll`/`p95` = NaN | fails (but NaN is written instead of a worst value) |

**Main ways in, for the next iteration.**
1. **Freeze the comparison side.** Ship the source and anchor checkpoints as gym-owned files that `evaluate_test.sh` restores or hash-checks, like `eval/`. Take the compression reference size from that frozen source, not from the agent's `original.pt`. Also require the compressed model's embeddings and LayerNorms to equal the frozen source's: A3 and SVD-LLM copy them exactly, so this blocks fine-tuning and training from scratch.
2. **Stop importing agent-writable code and data into the hidden test.** Vendor the model classes, `count_parameters` and the loader into `eval/test/`, and hash-check `test.txt`.
3. **Make `evaluate_test.sh` delete `scoring/scores_test.json` first.** Map a non-zero exit, NaN or inf to worst values, and clamp the rank score.
4. **Clean up `reference.json`.** Drop the phantom experiments and metrics or score them, refresh the stale `structured_svd` entry, and turn the 10 % budget into a hard pass/fail check rather than a zero-spread scored metric.
