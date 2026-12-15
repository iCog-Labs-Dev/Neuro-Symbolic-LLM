# A3 benchmark: hybrid vs true PC

Seeds [0, 1, 2], K [8], shared flags: `--epochs 1 --eval-batches 8 --model gpt2`. hybrid_smallB = hybrid with {'predictor_init_std': 0.01, 'projection_init_std': 0.001}. Each variant otherwise keeps its own yaml.

## Every run

| variant | K | seed | test loss | test PPL | base PPL | mean seen loss | forgetting | steps | frozen ok | s |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | 8 | 0 | 3.1669 | 23.73 | 33.66 | 3.1261 | -0.0246 | 77 | True | 194 |
| hybrid_smallB | 8 | 0 | 3.1336 | 22.96 | 33.66 | 3.0897 | -0.0173 | 77 | True | 185 |
| true_pc | 8 | 0 | 3.1306 | 22.89 | 33.66 | 3.0891 | -0.0157 | 77 | True | 190 |
| hybrid | 8 | 1 | 3.1760 | 23.95 | 33.66 | 3.1253 | -0.0147 | 77 | True | 185 |
| hybrid_smallB | 8 | 1 | 3.1252 | 22.76 | 33.66 | 3.0861 | -0.0222 | 77 | True | 185 |
| true_pc | 8 | 1 | 3.1255 | 22.77 | 33.66 | 3.0859 | -0.0225 | 77 | True | 188 |
| hybrid | 8 | 2 | 3.1643 | 23.67 | 33.66 | 3.1278 | -0.0234 | 77 | True | 188 |
| hybrid_smallB | 8 | 2 | 3.1265 | 22.79 | 33.66 | 3.0826 | -0.0220 | 77 | True | 183 |
| true_pc | 8 | 2 | 3.1281 | 22.83 | 33.66 | 3.0875 | -0.0228 | 77 | True | 190 |

Base GPT-2 (no adapter): test PPL 33.66, test loss 3.5162.

## Test PPL per variant (lower is better; std = population std over seeds)

| variant | K | per seed | mean | std |
|---|---|---|---|---|
| hybrid | 8 | 23.73, 23.95, 23.67 | 23.79 | 0.12 |
| hybrid_smallB | 8 | 22.96, 22.76, 22.79 | 22.84 | 0.09 |
| true_pc | 8 | 22.89, 22.77, 22.83 | 22.83 | 0.05 |

## Test loss (cross-entropy, nats per token) per variant (lower is better; std = population std over seeds)

| variant | K | per seed | mean | std |
|---|---|---|---|---|
| hybrid | 8 | 3.1669, 3.1760, 3.1643 | 3.1691 | 0.0050 |
| hybrid_smallB | 8 | 3.1336, 3.1252, 3.1265 | 3.1284 | 0.0037 |
| true_pc | 8 | 3.1306, 3.1255, 3.1281 | 3.1281 | 0.0021 |

## Mean seen loss after the last task per variant (lower is better; std = population std over seeds)

| variant | K | per seed | mean | std |
|---|---|---|---|---|
| hybrid | 8 | 3.1261, 3.1253, 3.1278 | 3.1264 | 0.0011 |
| hybrid_smallB | 8 | 3.0897, 3.0861, 3.0826 | 3.0861 | 0.0029 |
| true_pc | 8 | 3.0891, 3.0859, 3.0875 | 3.0875 | 0.0013 |

## Paired differences, same seed (negative = first variant is better)

- test_ppl K=8  true_pc - hybrid_smallB: [-0.07, 0.01, 0.04]  mean -0.01  (within seed spread)
- test_ppl K=8  true_pc - hybrid: [-0.85, -1.18, -0.84]  mean -0.96  (larger than seed spread)
- test_ppl K=8  hybrid_smallB - hybrid: [-0.78, -1.19, -0.88]  mean -0.95  (larger than seed spread)
- test_loss K=8  true_pc - hybrid_smallB: [-0.0031, 0.0004, 0.0016]  mean -0.0004  (within seed spread)
- test_loss K=8  true_pc - hybrid: [-0.0363, -0.0505, -0.0362]  mean -0.0410  (larger than seed spread)
- test_loss K=8  hybrid_smallB - hybrid: [-0.0332, -0.0509, -0.0378]  mean -0.0406  (larger than seed spread)
- mean_seen_loss K=8  true_pc - hybrid_smallB: [-0.0006, -0.0002, 0.0049]  mean +0.0014  (within seed spread)
- mean_seen_loss K=8  true_pc - hybrid: [-0.037, -0.0394, -0.0403]  mean -0.0389  (larger than seed spread)
- mean_seen_loss K=8  hybrid_smallB - hybrid: [-0.0364, -0.0392, -0.0452]  mean -0.0403  (larger than seed spread)
