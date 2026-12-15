# Stage A3, true local-state predictive coding (FabricPC)

The hybrid A3 (`stages/stage_A/a3`) keeps the whole frozen suffix inside one tail node, so the task gradient reaches the
latents through the suffix Jacobian. This package splits the suffix into one FabricPC node per frozen block.

## What is reused and what is new
| Reused unchanged from `a3/` | New in `a3_true_pc/` |
|---|---|
| z nodes (Linear + Gaussian), task-map keys, `InferenceSGD`, `refresh_state`, `infer_and_compute_grads`, `compute_energy_curve`, `A3Model` (init, deploy, adapter params, predict_latents), `FrozenTail.energy`, runner, shared train loop | `FrozenBlockColumn`, `FrozenReadout`, `LatentColumn` nodes, `build_true_pc_graph`, `A3TruePCConfig` (+ `sigma_h2`, `delta_states`, `grad_rms`), `A3TruePCModel` |

Two existing files got backward-compatible edits: `a3_graph.py` (optional `state` field in `A3GraphResult`) and
`experiments/run_stage_a3.py` (optional keyword parameters of `parse_args`/`run_one`/`main`; defaults reproduce the hybrid run).

## Objective (summed over tokens; the graph energy)
```
E = sum_i ||h_i - mu_i||^2 /(2 sh2)  +  sum_l ||z_l - act(h0_l A_l)||^2 /(2 sz2)  +  [ CE + lambda_kl * KL(p_base||p) ]
mu_i = F_i(h_(i-1)) + s z_i B_i  (column only on adapted layers)        CE/KL at the readout of the top block state
```
Inference: K synchronous FabricPC steps, `x <- x - eta * dE/dx`, parameters fixed, states start at the feedforward model.
Learning: `pc_weight_gradients` with the settled states fixed. CE and KL reach `A`, `B` only through the settled errors.
**True PC is a training rule only.** Deployment is the label-free feedforward model `z = act(h0 A)`; no settling at test time.

## Coordinates and gradient scaling
- `delta_states: true` (default in the yaml): states are deviations from the feedforward reference and block predictions use
  `jax.jvp`. This is the energy linearised around the feedforward point, not the full nonlinear energy. It exists because
  GPT-2 hidden states are 1e2..1e3 and the learning signal shrinks by about eta per hop, so absolute coordinates lose it in
  float32. `delta_states: false` (absolute states) is kept as the control and is what most unit tests use.
- `grad_rms: 0.001`: every non-zero A/B gradient tensor is rescaled to this RMS before Adam. The raw local gradients are
  1e-14..1e-5 of the exact ones, so the update is a **normalised local gradient**, not the pure local rule.

## K and the layers
With the window 7..11 and no highway, `H_i` first moves at step `12-i`; `B_l` has a gradient for `K >= 12-l`, `A_l` for
`K >= 13-l`. Every column trains only for `K >= 6`; the config uses `infer_steps: 8`.

## Results (GPT-2, layers 7-10, rank 16, rocstories, 3 tasks, 1 epoch, K=8, 8 eval batches, seeds 0 1 2)
Full table: `docs/a3_true_pc_benchmark.md`.

All runs: K=8 for every node (one shared inference step count and rate, eta_z=0.001), GPT-2 layers 7-10, rank 16,
rocstories, 3 sequential tasks, 1 epoch, 8 eval batches, seeds 0 1 2. Base GPT-2: test PPL 33.66, test loss 3.5162.

| variant | test PPL | test loss | mean seen loss |
|---|---|---|---|
| hybrid (first A3, larger B init) | 23.79 +- 0.12 | 3.1691 +- 0.0050 | 3.1264 +- 0.0011 |
| hybrid, small B init | 22.84 +- 0.09 | 3.1284 +- 0.0037 | 3.0861 +- 0.0029 |
| true PC | 22.83 +- 0.05 | 3.1281 +- 0.0021 | 3.0875 +- 0.0013 |

(mean +- population std over 3 seeds; lower is better.)

- True PC matches the hybrid with the same init (paired difference -0.008 PPL, within seed spread). The gap to the first
  hybrid is the init, not the learning rule.
- Gradient check (`experiments/diagnose_a3_true_pc.py`, one batch): at `eta_z = 0.001` the local gradient has cosine +1.000
  with the exact gradient of the deployed CE for K = 6, 8, 12 in all four layers. At 0.003 the top layer degrades (K=8) or
  the inference diverges (K=12); 0.01 diverges. `eta_z = 0.001` is the only stable setting here.
- PC energy stays about 1e-6: the states barely move, so near-parity with backprop is expected. **No exact-gradient control
  was run**, so these results do not show that the local rule is better, or that `grad_rms` is not what drives the gain.
- Forgetting is negative because all three tasks come from the same domain; it is not evidence of continual learning.

## Run
```
pytest tests/residual/stage_A/test_a3_hybrid.py -q
pytest tests/residual/stage_A/test_a3_true_pc_model.py tests/residual/stage_A/test_a3_true_pc_inference.py \
       tests/residual/stage_A/test_a3_true_pc_learning.py tests/residual/stage_A/test_a3_true_pc_objective.py \
       tests/residual/stage_A/test_a3_true_pc_delta.py -q
python experiments/run_stage_a3_true_pc.py --K 8 --epochs 1 --eval-batches 8 --model gpt2
python experiments/diagnose_a3_true_pc.py --model gpt2 --Ks 6 8 12 --etas 0.001 0.003 0.01
python experiments/benchmark_a3_true_pc.py --K 8 --seeds 0 1 2 --epochs 1 --eval-batches 8 --model gpt2
```
The yaml section is named `a3_hybrid` only because the shared config loader accepts that name; `A3TruePCConfig` parses it.

## Known limits
- Locality is block level (attention mixes tokens inside a block).
- One block is evaluated through `run_with_interception`. Under jit the shared prefix is deduplicated and later layers are
  dead code; with `--no-jit` each block node re-runs the prefix and is much slower. Swap `block_output` for a native
  per-block call if the substrate gains one.
- `FrozenReadout` assumes the substrate calls `modify_fn` for the last block and feeds its return value to the final norm
  and head. `test_each_block_node_reproduces_the_frozen_model_gate` checks this on the real model.
- 3 seeds, 1 epoch, 1 test domain, K=8; no masked-backprop or exact-gradient baseline yet.
- Pin the FabricPC revision when reproducing (tested with v0.6.0).