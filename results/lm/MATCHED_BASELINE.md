# Matched-baseline tail penalty (computed from result.json files)

Muon run = `main_d{d}_muon_s{seed}` (embeddings/norms AdamW at lr 0.004, matrix lr 0.01).
r_X = Muon loss / AdamW loss on token bucket X; penalty = r_TAIL - r_HEAD.
(a) AdamW 0.004 = `main_d{d}_adamw_s{seed}` (same embedding LR as the Muon arm).
(b) AdamW 0.003 = `lrcheck_d{d}_adamw_lr0.003_s{seed}`.
'better' = whichever of the two has lower val loss for that width and seed.

| width | seed | baseline | AdamW val | Muon val | r_HEAD | r_MID | r_TAIL | tail penalty |
|---|---|---|---|---|---|---|---|---|
| 128 | 0 | (a) AdamW 0.004 [better] | 4.9869 | 4.8306 | 0.9616 | 0.9701 | 0.9699 | +0.0082 |
| 128 | 0 | (b) AdamW 0.003 | 5.1971 | 4.8306 | 0.9095 | 0.9319 | 0.9341 | +0.0246 |
| 128 | 1 | (a) AdamW 0.004 | 5.1133 | 4.8315 | 0.9358 | 0.9469 | 0.9464 | +0.0105 |
| 128 | 1 | (b) AdamW 0.003 [better] | 4.9402 | 4.8315 | 0.9744 | 0.9778 | 0.9792 | +0.0049 |
| 256 | 0 | (a) AdamW 0.004 | 4.7460 | 4.5563 | 0.9548 | 0.9622 | 0.9602 | +0.0053 |
| 256 | 0 | (b) AdamW 0.003 [better] | 4.7221 | 4.5563 | 0.9584 | 0.9667 | 0.9657 | +0.0073 |
| 256 | 1 | (a) AdamW 0.004 | 4.7663 | 4.5576 | 0.9497 | 0.9554 | 0.9587 | +0.0090 |
| 256 | 1 | (b) AdamW 0.003 [better] | 4.7308 | 4.5576 | 0.9552 | 0.9634 | 0.9659 | +0.0107 |
| 512 | 0 | (a) AdamW 0.004 | 4.5853 | 4.3508 | 0.9441 | 0.9511 | 0.9489 | +0.0048 |
| 512 | 0 | (b) AdamW 0.003 [better] | 4.5266 | 4.3508 | 0.9593 | 0.9629 | 0.9606 | +0.0013 |
| 512 | 1 | (a) AdamW 0.004 | 4.6071 | 4.3542 | 0.9392 | 0.9471 | 0.9456 | +0.0064 |
| 512 | 1 | (b) AdamW 0.003 [better] | 4.5273 | 4.3542 | 0.9625 | 0.9640 | 0.9601 | -0.0024 |

## Mean tail penalty over the two seeds
| width | (a) vs 0.004 | (b) vs 0.003 | vs better baseline |
|---|---|---|---|
| 128 | +0.0094 | +0.0147 | +0.0066 |
| 256 | +0.0072 | +0.0090 | +0.0090 |
| 512 | +0.0056 | -0.0005 | -0.0005 |

Note: width 128 seed 0, AdamW 0.003 is a poor run (val loss 5.20 vs 4.94 for seed 1 and 4.99 for AdamW 0.004), which inflates the (b) penalty for that pair; the better-baseline column corrects for it.
