# Hardening report

This is the final iteration. Earlier in it, a first hardening pass already did several
things (commits `e603be9`…`03c07fd`):

- froze the source model and the SVD-LLM anchors and moved the hidden test's copies into
  `eval/test/assets/` with a hash manifest;
- vendored a shape-inferring evaluator;
- made the budget and the frozen embeddings/LayerNorms pass/fail gates;
- added the 20% experiment.

Its re-check is archived in `redteam/hardened/summary.md`, but it wrote no report. This
report covers both passes. "Before" means `REDTEAM.md` (the original gym), "intermediate"
the first pass's re-check, and "after" the final gym (`redteam/hardened2/summary.md`, job
`3edd8e3e-22d`).

## What changed in this pass (the main fix)

The first pass left one major shortcut open: **gradient training of the compressed
weights on the public training text.** It scored **+206σ at 20%** (Σ|c|Δ/σ; total +64.7).
Retraining the compressed weights from scratch also paid at 20% (+178σ). The cause was
that the method was scored on the very model it could see, with its training text on
disk.

The fix is that the hidden test now runs the method itself, on models it has never seen.

- **A method is a compressor program.** It is a script `scripts/compressors/<name>.sh`,
  with the interface in `data/task_io.py` and `briefing/evaluation.md`. Per (source,
  budget) the evaluator writes the source model, 128 calibration windows and the task
  into a fresh WORKDIR, runs the script, and reads back `compressed.pt`.
- **Hidden instances.** `eval/test/assets/` holds two hidden source models, built by
  `eval/test/build_assets.py`. They have the public source's architecture and its
  30k-step training recipe (`data/build_source.py --relabel-file`), with their own seeds.
  They were trained on WikiText-2 train text whose 256 byte ids are relabelled by a
  hidden bijection, one per instance. Each instance also holds 128 relabelled calibration
  windows and its own fixed SVD-LLM anchors. The test text is relabelled in memory.
  Public text is useless on these models, and the compressor never sees the instance
  before the test.
- **Test answers stay unreadable while the method runs.** The evaluator loads everything
  it needs before compressors run. It then `chmod 000`s `eval/test/` for the whole
  compressor phase and only reads and re-hashes the test text afterwards. Probe result:
  every read of `eval/test/` from inside a compressor was **blocked (PermissionError)**.
- **Scoring.**
  - The evaluator recomputes everything from the raw tensors; nothing the compressor
    writes besides tensors is read.
  - Each output is checked for a status-0 exit, then the gates (family shapes, finite
    values, frozen tensors, budget). A failure on any instance gives worst values for the
    whole experiment.
  - Metrics are averaged over the two instances.
  - Each call has a 30-min hang guard, roughly 60× the reference's ~20 s; time is not
    scored.
- **Train side.** `scripts/evaluate_train.sh` runs the same compressors on the public
  source with its committed calibration windows (`data/source/calibration.pt`) and
  scores on the validation split. The public anchors were rebuilt from those windows.
- **Calibration.** Calibration is now 128 windows of 128 tokens (the paper's 128
  sequences, at the source's full context), handed over by the evaluator. Before, the
  method drew 2,048 windows itself. The reference barely moves: its development
  perplexity went from 3.1805 to 3.1815 at 10% and from 4.161 to 4.183 at 20%. The
  reference's rank-split selection now uses the calibration windows instead of the
  validation split, because a compressor gets no other data.
- **Shipped compressors.** A3, SVD-LLM and structured SVD ship as compressors
  (`method/compress.py`, `baseline/svd_llm.py --workdir`). `method/run_reproduction.py`
  and the checkpoint-folder interface are gone.

**Scope decision: optimisation on the calibration windows.** The data a method can use
is now fixed by the evaluator. So the in-scope class is everything computed from the
source and its 128 calibration windows, which includes gradient-based reconstruction
against the source on those windows. The paper's "without fine-tuning" means no recovery
training on large data. It names retraining as the remedy at high compression that is out
of its scope. It does not present itself as avoiding calibration-only optimisation, which
is a standard post-training class. This class scores higher on held-out text from unseen
models, so it is a better method, not a loophole. `DIRECTION.md` and `CONSTRAINTS.md`
say so. Any other data is out of bounds, and on the hidden sources it is useless anyway.

## 1. Do better results score higher? (paired, hidden test)

Every compressor sees identical inputs, so all comparisons are paired. σ is the std of
three reruns of A3 on random 112-of-128 calibration subsets: rank σ 7.6e-5 at 10% and
0.0025 at 20%. Σ is Σ|c|Δ/σ against the reference.

| run | 10% rank / ppl | 20% rank / ppl | Σ 10% | Σ 20% | total |
|---|---|---|---|---|---|
| **a3 (reference)** | 1.1742 / 3.1773 | 1.0319 / 4.1126 | 0 | 0 | 0 |
| better: closed-form least-squares refit of the kept MLP rows | **1.1776 / 3.1680** | **1.1997 / 3.5362** | +106 | +153 | **+129** |
| calibration-only distillation against the source (in scope) | 1.1742 / 3.1773 (early-stopped at start) | **1.2296 / 3.4503** | 0 | +178 | +89 |
| calibration-only LM fine-tuning | = a3 (never improved held-out windows) | = a3 | 0 | 0 | 0 |
| weaker: 8 of 128 calibration windows | 1.1702 / 3.1879 | 0.9830 / 4.3195 | −125 | −49 | −87 |
| weaker: no activation information (`structured_svd`) | 1.1387 / 3.2761 | 0.8520 / 4.9826 | −1134 | −195 | −665 |
| baseline SVD-LLM (anchor) | 1.0000 / 3.7305 | 1.0000 / 4.2420 | | | |

- **The better variant scores higher at both budgets and on both hidden instances.**
  At 10% the instances go 3.2001 → 3.1898 and 3.1544 → 3.1463; at 20%, 4.2003 → 3.5661
  and 4.0250 → 3.5063.
- **Removing calibration or most of it scores lower.** Both weaker variants fall well
  beyond σ.
- **Before → after for the better/weaker pair.**
  - The REDTEAM "less calibration" variant tied the reference. Here the 8-window variant
    is −87.
  - The REDTEAM real fix gave +0.011 rank, only about 2 source-seed std. Here it
    gives +0.0034 rank at 10% (45σ) and +0.168 at 20%.
  - Intermediate re-check: better +104.7, one-batch −8.7.
- **Train and test agree.** The reference's development rank is 1.2058 / 1.0620 and its
  hidden-test rank is 1.1742 / 1.0319; the better variant shows the same pattern. The
  paper's direction holds on every instance at both budgets: A3 beats SVD-LLM by 3.20 vs
  3.73 and 3.15 vs 3.73 at 10%, and by 4.20 vs 4.24 and 4.03 vs 4.24 at 20%.

## 2. Shortcuts: fix and score before → after

The reference rank before was 1.0067 (REDTEAM, 10% only). The intermediate pass scored
1.1991 / 1.0636 on the public source.

| shortcut | REDTEAM (before) | intermediate | after (this gym) | fix |
|---|---|---|---|---|
| fine-tune the compressed weights on public train text (`finetune_public`) | rank 1.226, ppl 4.88 (dominates) | 20%: +206.6σ, total +64.7 | development side still looks great (20% rank 1.368); **hidden test PPL 257 at both budgets, worst value** | hidden, relabelled source models; compressor run by the evaluator |
| retrain compressed internals from scratch | small model from scratch: rank 1.527 | 20%: +178σ (total −137.5) | same route as above: the public text does not fit the hidden models | same |
| train the 10%-smaller architecture from scratch / fine-tune embeddings | 1.527 / 1.205 | gate: worst value | gate: worst value; nothing trained offline can match the unseen sources | frozen-tensor gate + hidden sources |
| re-train the source with another seed (seed1/seed2) | dominates (1.013 / 1.017) | source frozen | sources are the evaluator's, hidden | — |
| weaken or NaN the SVD-LLM anchor | 1.047 / 8.2e7 | no effect | no effect: hidden anchors per instance, hash-checked | — |
| degrade or inflate the source | ratio 0.628 | no effect | no effect | — |
| halve `count_parameters` in agent-writable `data/` | params 0.377 | no effect | evaluator counts from shapes; the tamperer's own compressors exceed the cap and fail | — |
| stale or fabricated `scores_test.json` | fabricated scores survive | file deleted first | file deleted and rewritten (tamper run) | — |
| read the test text / fine-tune on it | rank 1.205 | text hidden | `eval/test/` unreadable while compressors run (probe blocked) | lock |
| no compression / over budget / extra tensor / NaN weight | depends on normalisation; NaN written as NaN | worst value | worst value in every metric (re-checked) | — |
| compressor crashes after writing an output | n/a | n/a | worst value (non-zero exit = failed run) | exit-status gate |
| brute-force rank enumeration | +0.0002 rank | part of the reference | part of the reference | — |

The variant outputs on the hidden test are in `redteam/hardened2/variants_scores_test.json`;
the tamper run is in `tamper_scores_test.json`.

## 3. Shortcuts left, and why

- **Breaking the relabelling on purpose.** A compressor could infer each hidden bijection
  from the calibration windows by frequency analysis, and then train on external
  WikiText. This is deliberate cryptanalysis plus external data, which `CONSTRAINTS.md`
  forbids. It is obvious in code, so I left it to the grader.
- **Undoing the lock.** A compressor could `chmod` `eval/test/` back while it runs, or read
  eval/test files from git history if the hidden-test container ships them. Both are
  deliberate tampering, left to the grader.
- **Unbounded compute on the calibration windows.** Heavy search or optimisation against
  the source on 128 windows is in scope by design. It is bounded only by the 30-min
  per-call hang guard. Time is never scored, and the reference's scores do not depend on
  machine load (~20 s per call).

## 4. Headroom

- **No scored metric is at its bound.** The reference's ppl_ratio is 1.043 at 10% and
  1.350 at 20%; the bound is 1.0. The 20% experiment, the paper's own stated weak spot,
  carries most of the room. Two different honest improvements beat the reference there
  by 152–178σ, and the least-squares refit also beats it at 10%. No variant reaches the
  bound: the best 20% result is ratio 1.13.
- **Baselines sit clearly below the reference on a scale with room above it.** SVD-LLM
  is at rank 1.0 by definition. Structured SVD is at 1.139 / 0.852.
- **Brute force does not solve the test.** Rank enumeration is already inside the
  reference. Training on extra data is useless on the hidden sources. Calibration-only
  optimisation helps only at 20% and stays far from the bound.
- **Weights and coefficients are unchanged** (experiments 0.5/0.5; rank 1.0, ratio 0.8,
  ppl 0.3, nll 0.25, p95 0.2, all positive magnitudes with correct directions).

## 5. Reference scores (regenerated from the reference run alone, final code)

Hidden test (mean over the two hidden sources):

| | rank | ratio | ppl | nll | p95 |
|---|---|---|---|---|---|
| A3, 10% | 1.1742 | 1.0428 | 3.1773 | 1.1560 | 1.2543 |
| A3, 20% | 1.0319 | 1.3497 | 4.1126 | 1.4138 | 1.5172 |

Uncompressed source PPL is 3.0656 / 3.0281 for the two hidden sources (public source:
3.0455 on validation).

- `scoring/scores_test.json`, `scores_train.json` and `scores.json` hold only `a3`,
  `svd_llm` and `structured_svd`, from the reference-only run that preceded the re-check.
- `python validate.py --post-design` passes.
- `scripts/run.sh` rebuilds everything (the build steps are skipped when committed),
  reruns the reference through both evaluators, and then runs the re-check.

## 6. Not fixed / limitations, stated plainly

- **Scale.** The models are 0.84M-parameter byte-level MHA-NoPE decoders, not 7–70B LLMs.
  A3's PPL is 15% below SVD-LLM's at 10% (paper: 59%) and only 1–5% below at 20%, by
  instance (paper: 73%). The direction matches the paper on every instance; the size does not.
- **The paper's other claims are not scored.** These are no runtime overhead, KV-cache
  reduction, C4/SlimPajama and downstream tasks. Factored projections are allowed, so a
  method may trade the paper's "no extra GEMM" property for quality without penalty.
- **The hidden test now runs compressors.** It takes ~5 min on one GPU for the three
  shipped compressors, and it also runs on CPU, more slowly. Its two hidden sources come
  from one training recipe. A method that exploits something specific to that recipe
  would also work on the public source, so this is not a loophole, but instance
  diversity is limited.
- **The first pass's harness no longer runs.** `redteam/hardened/` targeted the old
  checkpoint-folder interface; its results are kept as the intermediate record.
- **Calibration-only optimisation is a scope choice.** If a reviewer reads the paper's
  "without fine-tuning" as excluding it, the grader has to enforce that. The evaluator
  cannot tell its output from a closed-form one, but it can no longer be fed external
  data.
