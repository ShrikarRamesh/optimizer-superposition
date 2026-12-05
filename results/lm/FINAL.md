# Final LM comparison (pre-registered 2026-12-04)

## A) Muon vs the better AdamW (LR 0.003 or 0.004, whichever has lower val loss for that width and seed)
| width | seed | AdamW lr | AdamW val | Muon val | r head | r mid | r tail | tail penalty |
|---|---|---|---|---|---|---|---|---|
| 128 | 0 | 0.004 | 4.9869 | 4.8306 | 0.9616 | 0.9701 | 0.9699 | +0.0082 |
| 128 | 1 | 0.003 | 4.9402 | 4.8315 | 0.9744 | 0.9778 | 0.9792 | +0.0049 |
| 256 | 0 | 0.003 | 4.7221 | 4.5563 | 0.9584 | 0.9667 | 0.9657 | +0.0073 |
| 256 | 1 | 0.003 | 4.7308 | 4.5576 | 0.9552 | 0.9634 | 0.9659 | +0.0107 |
| 512 | 0 | 0.003 | 4.5266 | 4.3508 | 0.9593 | 0.9629 | 0.9606 | +0.0013 |
| 512 | 1 | 0.003 | 4.5273 | 4.3542 | 0.9625 | 0.9640 | 0.9601 | -0.0024 |

Verdicts (each seed must pass separately where stated):
- H-LM1a tail penalty > 0 at width 128 in every seed: PASS (+0.0082, +0.0049)
- H-LM1b mean penalty decreases with width: FAIL (128: +0.0066, 256: +0.0090, 512: -0.0005)
- H-LM2 Muon tail loss <= AdamW at every width: PASS (128: 0.9746, 256: 0.9658, 512: 0.9604)


## B) AdamW -> Muon at 30% vs pure AdamW (LR 0.003, same start) and pure Muon
| width | seed | AdamW val | switch val | Muon val | switch: r head | r tail | penalty | Muon penalty (vs same AdamW) | share of Muon's gain kept |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 0 | 5.1971 | 4.8751 | 4.8306 | 0.9221 | 0.9419 | +0.0198 | +0.0246 | 0.88 |
| 128 | 1 | 4.9402 | 4.8704 | 4.8315 | 0.9825 | 0.9863 | +0.0039 | +0.0049 | 0.64 |
| 256 | 0 | 4.7221 | 4.6346 | 4.5563 | 0.9781 | 0.9831 | +0.0050 | +0.0073 | 0.53 |
| 256 | 1 | 4.7308 | 4.6250 | 4.5576 | 0.9724 | 0.9792 | +0.0068 | +0.0107 | 0.61 |
| 512 | 0 | 4.5266 | 4.4664 | 4.3508 | 0.9826 | 0.9884 | +0.0058 | +0.0013 | 0.34 |
| 512 | 1 | 4.5273 | 4.4798 | 4.3542 | 0.9892 | 0.9895 | +0.0003 | -0.0024 | 0.27 |

- H-SW1 switch's tail penalty < Muon's tail penalty, every width x seed: FAIL (4/6)
- H-SW2 switch val loss < pure AdamW val loss, every width x seed: PASS (6/6)

