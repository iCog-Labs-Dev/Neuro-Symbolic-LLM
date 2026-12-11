# Stage A benchmark metrics

Run the complete pipeline from the repository:

```bash
bash scripts/run_benchmark_full.sh --profile headline
```

Or run its independent steps:

```bash
python -m benchmark.benchmark run --output-dir runs/benchmark
python -m benchmark.summary --output-dir runs/benchmark --report-dir docs/stage_A_results
python -m benchmark.visualization --output-dir runs/benchmark --report-dir docs/stage_A_results
```

The benchmark defaults to `run`: plan if no manifest exists, train/resume, then
evaluate. `plan`, `train` and `eval` are standalone commands. Summary and
visualization consume saved artifacts without retraining. Use module invocation,
not direct execution of the Python files.

## Data path audit

The old benchmark used both paths: `_command`/`train_manifest` launched the
three `experiments/run_stage_a*.py` runners as subprocesses;
`_load_deployed_metrics` independently imported `load_runtime_data` to rebuild
checkpoint evaluation data. The runners use the shared loader, training loop
and stage evaluation. This split is retained.

The benchmark no longer invents domains or requires LexGLUE names.
`--runtime-config` selects YAML (default `configs/runtime_datasets.yaml`), and
`--runtime-source` optionally overrides `runtime.source`. The shipped YAML
defaults to ROCStories (`stories`); `--runtime-source separate` selects its
existing LexGLUE configuration. Task discovery and name validation belong to
the loader. `--task-order` and `--heldout-task` are forwarded only when supplied.
Config-defined ordering and held-out settings remain available to the loader.

Planning uses a neutral source tag when no order is supplied. Completion reads
`meta.json` → `runtime_data.task_order` into the manifest and condition, and adds
a deterministic task-order digest to the public run ID. `planned_run_id` and
`requested_task_order` retain original identity for paths and resume. Evaluation
replays the materialized runtime YAML and realized order. The `heldout` protocol
requires explicit `--heldout-task`; `commutator` requires explicit `--task-order`.
No names are guessed, including in stories mode.

## Shared metrics plus A4 symbolic metrics

No benchmark scores are embedded here. Evidence descriptions below specify
implemented measurements, not claims that a model run has succeeded.

| Group | Metric | Evidence and availability on ROCStories |
|---|---|---|
| Internal | Residual compressibility | Shared guarded ratio of validation-loss improvements across matched ranks. N/A for a single rank or nonpositive/too-small reference improvement. |
| Internal | Task-gradient conflict | Shared gradient-conflict formula on mean CE gradients from fixed, task-specific training batches at the final checkpoint. Diagnostic only; no updates. Requires at least two tasks. |
| Internal | Residual direction redundancy | Mean absolute pairwise cosine of distinct columns of A (read directions) and rows of B (write directions), using the shared residual_redundancy formula. Report averages the read/write values across layers; evaluation.json retains both. |
| Internal | Ablation prediction MAE | MAE between quadratic gate-space predictions and actual test-loss changes after zeroing sampled rank-channel write rows. |
| Internal | Ablation rank correlation (Spearman) | Shared tie-aware Spearman on the same paired predictions/effects. N/A only when fewer than two pairs exist or either vector is constant (or evaluation fails). |
| External | Validation loss | Mean final validation CE across tasks from runner results. |
| External | Perplexity | Exponential of mean final validation loss. |
| External | Held-out test loss | Mean task test CE from runner results; test split is distinct from validation. |
| External | Held-out test perplexity | Exponential of mean task test CE. |
| External | Validation-loss forgetting | Shared runner's final mean validation-loss forgetting. |
| External | Backward transfer (CE) | Mean `L[j, j] - L[T-1, j]` across sequential tasks with distinct validation splits (`T >= 2`); N/A on shared validation, joint, or single-task runs. |
| External | On-domain KL drift | Final checkpoint versus frozen base on loader-provided held-out test batches. |
| External | Token accuracy | Correct next-token predictions using the shared masked-token formula on test batches. |
| External | Calibration ECE | Shared calibration bins pooled over test batches within each dataset. |
| Internal | Representation fracture | A4 representation diagnostic; A1-A3 are N/A. |
| Internal | Mean off-diagonal overlap | A4 factor-organization diagnostic; A1-A3 are N/A. |
| Internal | Bank-key mean absolute cosine | A4 fixed-bank geometry diagnostic; A1-A3 are N/A. |
| Internal | Query silhouette | A4 query-cluster diagnostic; A1-A3 are N/A. |
| Internal | Capacity sensitivity delta recall @8 | Range of implemented A4 capacity-control positive macro recall values at depth 8; N/A when controls are absent. |
| Internal | A4 latency means and p95 | A4 latency contract values for step, CPU index, communication, transfer-only copy, full bridge p95, and communication p95. |
| External | A4 retrieval precision and recall @1/@4/@8/@16 | A4 positive-only macro/micro precision and recall at the listed depths; A1-A3 are N/A. |
| A4 Run Evidence | Mean seen loss | Final mean seen validation CE from `sequential_aligned` `results.json["mean_seen_loss"]` when distinct task validation splits exist; N/A on shared validation or `runtime_sequential`. |
| A4 Run Evidence | Key loss, Value loss | Per-task and final mean `key`/`value` alignment losses from `sequential_aligned` `results.json["task_metrics"]`; N/A in `runtime_sequential` (CE-only). |
| A4 Run Evidence | Gradient norms | Mean and max of `gradient_norm` and `*_grad_norm` logged on `train` events in `metrics.jsonl`. |
| A4 Run Evidence | Training step mean | Per-step `mean_step_time` (s for A1-A3) and `training_step_mean_ms` (ms for A4) in `REPORT.md`, A4 Run Evidence, and `metrics.json` (`N/A` with reason when omitted). |
| A4 Run Evidence | Run wall time (includes evaluation and checkpointing) | Subprocess wall-clock duration timed by `train_manifest` (includes runner evaluation and checkpointing, not pure step time). |
| A4 Run Evidence | Non-finite updates | A4 aborts on the first non-finite value; reports `0` for completed runs and counts failed/aborted runs separately. |

Missing measurements are N/A with reasons. Checkpoint metrics are aggregated
across dataset values in report tables. Token accuracy is a language-model measure,
not classification or story-ending task accuracy. Reports also show the token
accuracy breakdown for each dataset. Reports compare A1/A2/A3 on matching conditions and data fingerprints, and
include A4 as an independently reported fourth stage, with A4 symbolic metrics added
as columns to the existing Internal and External tables. A3 K selection uses validation
loss on common seeds/data across K; test values do not select K. Operational
scores are excluded; `params_unchanged` remains a run-validity field.

ROCStories supplies `rocstories_task_1..N` training chunks but one shared test
split keyed by the configured dataset name (normally `rocstories`). Evaluation
iterates the loader's test dictionary, not the task list. It does not duplicate
the same test set under each task name. Task-gradient conflict uses each task's
own training blocks because stories validation/test data are shared; these
diagnostic gradients must not be interpreted as held-out generalization evidence.

### Ablation probe and research-plan alignment

The probe follows the quadratic approximation in research plan v8 section 7.8
and Appendix B. Each selected residual rank channel has a scalar gate on its
row of B. All gates start at 1; an ablation changes one to 0, so its perturbation
is -1. Predictions are `-g_i + F_ii / 2`, where `g_i` is the held-out mean CE
gate gradient and `F_ii` is the mean squared **per-sequence** CE gate gradient.
Both are weighted by valid next-token counts. This is a diagonal empirical
Fisher in gate coordinates, a sequence-level curvature approximation, not the
exact hidden-state Hessian or token-level Fisher. Prediction quality is measured,
not assumed; negative correlation or large errors are retained.

Up to 16 evenly spaced channels across sorted layers are selected without
consulting outcomes. Actual signed effects are `CE(ablated) - CE(full)` on the
same fixed test sequences. No ablation outcomes are used to fit the predictor.
Evaluation saves gradients, Fisher diagonals, predictions, measured effects,
baseline/ablated losses, dataset names and sample counts under
`deployed_evaluation.ablation_fidelity`. MAE and Spearman pool component/dataset
pairs equally. A3 uses deployed K=0 behavior, as for all checkpoint metrics.
This adds reverse passes per test sequence and forward passes per selected
channel; it does not retrain or alter the checkpoint.

Residual direction redundancy matches sections 2.5 and 7.9: overlap of the
actual read/write directions. It replaces invariant redundancy in benchmark
tables and figures; the shared metric formulas remain unchanged. Previously
saved invariant values are not reinterpreted as direction redundancy.

### Refresh an existing run without retraining

On the original training host, update `benchmark-final`, retain the original
run directory with its manifest, materialized configs, metadata and checkpoints,
then run the following with `RUNS_DIR` set to that directory:

```bash
python -m benchmark.benchmark eval --output-dir "$RUNS_DIR"
python -m benchmark.summary --output-dir "$RUNS_DIR" --report-dir docs/stage_A_results
python -m benchmark.visualization --output-dir "$RUNS_DIR" --report-dir docs/stage_A_results
```

The general report is generated at
`docs/stage_A_results/stage_A/comparison/stage_a_general_report.md`.
An uploaded Markdown report by itself cannot reconstruct checkpoint metrics.
Do not run `plan` or `train` to refresh completed runs. Summary/visualization
alone also cannot repair an old evaluation.json; run checkpoint `eval` first.

Smoke, headline and full profiles default to ranks `(4, 8, 16)` through
`DEFAULT_RANKS`. Use `--ranks` to override the sweep. Compressibility requires
at least two matched ranks and a sufficiently positive reference improvement;
otherwise it remains N/A. The full profile also requests named heldout and
commutator protocols: supply their task names or use
`--protocols sequential joint`. Rank comparisons match method, seed, K,
protocol, realized order, held-out set and runtime data fingerprint.

## A4 integration and metric evidence

The benchmark launches A4 for every requested seed and rank. It requires a
unique completed A3 run with the same shared configuration, including the model,
adapter layer selection, sequence and batch sizes, evaluation budget, runtime
dataset splits and task order. Current A4 protocols use a sequential A3
reference. Joint A3 runs are ineligible. If multiple A3 training K values
qualify, set `--a4-a3-k` to select one or set `a4_a3_run_id` on an individual
manifest row. Each A4 result records the exact A3 run ID, checkpoint path and
hash, shared-condition fingerprint, realized task order, and model revision
and tokenizer identity.

Pairing uses the A3 effective config, runtime metadata and completed benchmark
manifest to check the shared settings. It verifies the final checkpoint against
both the benchmark artifact index and the original checkpoint SHA-256 sidecar.
The benchmark enables `--record-a4-pairing` for A3 attempts planned with A4:
the ordinary artifacts identify the model and dataset by name and settings, but
do not identify the loaded model revision, tokenizer, or exact token blocks.
Rerun A3 through the benchmark if its attempt lacks that pairing evidence.

Aligned benchmark inputs must belong to the corresponding configured runtime
splits. Aligned training and evaluation still use the prepared JSONL artifacts.
Standalone exploratory A4 keeps the latest-checkpoint fallback.

- **Standalone aligned** is the benchmark default. It uses source JSONL and a
  bank-matched alignment artifact. The default `full` arm applies both
  alignment losses. Use `--a4-arms ce_only key_only value_only full` to run
  all four arms with weights `(0, 0)`, `(1, 0)`, `(0, 1)` and `(1, 1)`.
  Every arm starts from the canonical A4 configuration. The benchmark applies
  ablation weights in the materialized run YAML, and each arm has its own run
  ID and condition fingerprint. Each result also records the frozen A3-only
  baseline on the same validation and test inputs.
- **Sequential CE-only** uses `--a4-data-mode runtime` with the materialized
  runtime YAML, patterns and embeddings. The run records the effective seed,
  realized task order, epoch counts, per-task checkpoints and next-token evals.
  ROCStories uses one shared validation split. Its report shows validation CE
  and perplexity before training and after each task. For separate datasets
  with distinct task validation sets, the report includes the loss matrix and
  CE backward transfer, where positive values indicate improvement.
- **Sequential aligned** uses `--a4-data-mode sequential-aligned` (with optional
  `--a4-task-eval-sources`), launching `run_stage_a4.py` to emit
  `mode="sequential_aligned"` in `results.json` along with per-task `task_metrics`,
  continual CE/PPL matrices, backward transfer, and `mean_seen_loss` when distinct
  task validation splits are available. When `after_task[-1]` includes
  `shared_validation`, overall `Validation loss` and `Perplexity` read directly from
  `shared_validation` (reporting N/A if non-finite rather than falling back to group
  means so overlapping partitions are not double-counted), while continual-learning
  metrics stay built from the three held-out groups only; test CE/PPL reads `shared_test`.

The shared metric inventory is:

| Metric | A4 evidence | A1/A2/A3 |
|---|---|---|
| Validation loss, perplexity | Aligned `validation`, `after_task[-1]["shared_validation"]` when present (N/A if non-finite), or mean across per-task sequential `after_task[-1]` entries when `shared_validation` is absent | Computed by the shared evaluator |
| Held-out test loss, perplexity | Aligned `test` with `--test-sources`, or sequential runtime/aligned `test` splits (`shared_test`) | Computed by the shared evaluator |
| Validation-loss forgetting | Sequential evaluation on distinct task validation sets (`higher_is_better=False`) | Shared runner output |
| Backward transfer (CE) | Mean `L[j, j] - L[T-1, j]` in `results.json` or from sequential `loss_matrix` | Computed from saved sequential `loss_matrix` in `benchmark.py` (when `T >= 2` and non-shared) |
| Mean seen loss | `sequential_aligned` `results.json["mean_seen_loss"]` when task validation splits exist; N/A with reason on shared ROCStories validation or `runtime_sequential` | Not in A4 Run Evidence |
| Key loss, Value loss | Per-task and final means from `sequential_aligned` `results.json["task_metrics"][task]["mean_per_update"]`; N/A with reason in `runtime_sequential` (CE-only) | N/A: continuous residual stages |
| Gradient norms (mean / max) | Mean and max of `gradient_norm` and `*_grad_norm` across `train` events in `metrics.jsonl` | Not in A4 detail table |
| Training step mean (`mean_step_time` / `training_step_mean_ms`) | Reported in ms in `REPORT.md`, A4 Run Evidence, and `metrics.json` when emitted by the A4 runner; N/A with reason otherwise | Reported in seconds (`mean_step_time`) in `REPORT.md` (`## Training step time`) and `metrics.json` |
| Run wall time (includes evaluation and checkpointing) | Runner subprocess wall-clock time measured by `train_manifest` (includes evaluation and checkpointing, not pure training step time) | Measured identically by `train_manifest` when run through benchmark |
| Non-finite updates | Reported as `0` for completed runs because the A4 trainer aborts on the first non-finite value; failed/aborted runs are counted separately | Not tracked as A4 counter |
| On-domain KL drift, token accuracy | Measured from `metrics/a4` representation reports on source-disjoint probe windows (`kl_base_to_model`, `next_token_accuracy`) | Shared evaluator |
| Calibration ECE | N/A: A4 representation probes do not emit calibration bins | Shared evaluator |
| Residual compressibility | Matched A4 runs at different continuous residual ranks, grouped by mode, arm and verified data and settings. Improvement is frozen-base validation CE minus full A4 validation CE on the same targets. Uses the highest available matched rank as reference and the shared minimum-improvement rule. | Shared evaluator |
| Task-gradient conflict | At the final checkpoint, differentiate mean batch CE on the first fixed evaluation-sized sample of each task's training blocks. Compute the shared pairwise `max(0, -cosine)` on the resulting gradients of `W_sym`, `b_sym` and `U_out` across layers. The residual stays frozen, padding is masked, and the alignment-only value predictor does not enter deployment CE. No updates are performed. Requires at least two finite, nonzero task gradients. | Shared evaluator |
| Residual direction redundancy | Shared read/write cosine redundancy of the actual A/B matrices in the A4 checkpoint's frozen companion archive. The evaluator verifies their fingerprint against both the final head checkpoint and training result. Symbolic projections do not form an A/B rank factorization. | Shared evaluator |
| Ablation prediction MAE and Spearman | Shared diagonal empirical-Fisher predictor and held-out CE interventions on continuous rank channels with the trained symbolic head active. Each intervention zeros one row of B and reruns retrieval. The local gate gradient treats retrieved candidates as fixed, as in deployment differentiation. Symbolic-head and alignment-only value-predictor ablations are N/A under this predictor. | Shared evaluator |

Benchmark `evaluate` writes these read-only measurements to
`evaluation_artifacts/<run-id>/internal/result.json` and includes them in
`evaluation.json`. Existing completed checkpoints can be evaluated with their
recorded model, data, bank and retrieval backend available. Runtime benchmark
checkpoints use the token split fingerprints saved with the A3 pairing.
Evaluation measures the current checkout's deployment and records any changed
training source paths in the artifact. A standalone aligned run has one training
task. Ablation requires held-out test targets, and Spearman requires at least
two nonconstant paired effects.
The report includes the reason when a measurement is unavailable.

A4-specific retrieval, representation, and latency measurements remain the
real outputs of `metrics/a4` and are included as columns in the existing
Internal/External comparison tables when their completed `result.json` artifacts
are present. Other implemented values (hit rate @8, MRR @8, key loss, value loss,
key alignment NLL, value squared error, writeback ratios, ANN exact-ID agreement,
gradient norm mean/max, run wall time, and non-finite update accounting) appear
in the A4 stage-specific report under `A4 Run Evidence` (with `Mean seen loss`
next to backward transfer). A1-A3 show N/A for A4-only metrics with explicit
reasons. Probe and latency values are aggregated from their recorded artifacts.
Missing optional diagnostic or sequential metrics
(including step time, latency, key/value loss, and mean seen loss when absent in
`runtime_sequential`) render as N/A with their reason in the evidence N/A column
and A4 detail table; no missing value is converted to `None`, `NaN`, or a
fabricated aggregate.

Example (replace paths with real, source-disjoint artifacts):

```bash
python -m benchmark.benchmark run --methods a1 a2 a3 a4 --seeds 0 \
  --a4-data-mode aligned --a4-arms ce_only key_only value_only full \
  --a4-train-sources path/to/train.jsonl \
  --a4-validation-sources path/to/validation.jsonl \
  --a4-alignment-labels path/to/alignment.json \
  --a4-patterns path/to/patterns.jsonl \
  --a4-embeddings path/to/embeddings.jsonl \
  --a4-test-sources path/to/test.jsonl \
  --a4-native-library path/to/libmork_native.so \
  --output-dir runs/benchmark-a4
python -m benchmark.summary --output-dir runs/benchmark-a4 --report-dir docs/stage_A_results
python -m benchmark.visualization --output-dir runs/benchmark-a4 --report-dir docs/stage_A_results
```

For aligned post-run diagnostics, add `--a4-post-eval --a4-probes path/to/probes.json`.
Use source-disjoint held-out documents with independently verified template IDs.
Optionally add `--a4-skip-latency` or `--a4-native-library PATH`. Diagnostics
are written outside immutable A4 run directories under
`<output-dir>/a4_post_eval/<run_id>/`; individual failures are recorded as N/A
and do not fail the benchmark. When the A4 MORK server is used, the benchmark
defaults to `MORK_SERVER_URL` if set or `http://127.0.0.1:8000` (matching
`docker-compose.yml` and `.env.example`); override per run with `--a4-mork-url URL`.

## Files and output ownership

- [benchmark.py](../benchmark/benchmark.py): planning, orchestration, evaluation,
  immutable artifact validation and shared pure helpers. Heavy imports are local.
- [summary.py](../benchmark/summary.py): Markdown/JSON tables, stage reports and
  dashboard. No matplotlib import; figure links require existing files.
- [visualization.py](../benchmark/visualization.py): matplotlib and PNG generation.
  Refreshes summary links after figures exist. Missing matplotlib produces an
  actionable error only when figures are requested.

Raw artifacts remain in `runs/benchmark`. Reports go to `docs/stage_A_results`,
resolved against the repository root regardless of current directory. Both
reporting CLIs accept `--report-dir`. Layout: `index.html`, `REPORT.md`,
`metrics.json`, `stage_A/A1`, `A2`, `A3`, `comparison`, and figure folders.
Matching files are overwritten; unrelated files are never removed.

`docs/stage_A_results` is deliberately tracked, not ignored. It is excluded from
both tracked diffs and untracked source fingerprints, so regenerating reports
does not invalidate resume. Source changes still invalidate provenance. Custom
report directories are not automatically excluded; use the default location
for this guarantee.

The wrapper supports `PROFILE`, `OUTPUT_DIR`, `REPORT_DIR`, `RUNTIME_CONFIG`,
`RUNTIME_SOURCE`, corresponding lowercase flags, and extra benchmark arguments
after `--`. Steps fail fast. JupyterHub notebooks are local-only; use the module
commands or shell wrapper above to run the pipeline from a fresh checkout.

## Validation limits

Planning and contract tests cover stories and separate sources. These checks
do not establish successful model training or ROCStories numeric performance.
Validate both runtime sources on the intended training host before drawing
performance conclusions.
