## Extended LR sweep (width 256, 25M tokens)
| opt | lr | val loss | head | tail |
|---|---|---|---|---|
| adamw | 0.001 | 5.3997 | 2.459 | 8.554 |
| adamw | 0.002 | 5.2924 | 2.419 | 8.358 |
| adamw | 0.003 | 5.2484 | 2.409 | 8.275 |
| adamw | 0.004 | 5.2759 | 2.423 | 8.308 |
| adamw | 0.008 | 5.4161 | 2.521 | 8.492 |
| muon | 0.005 | 4.9575 | 2.295 | 7.775 |
| muon | 0.01 | 4.9275 | 2.272 | 7.736 |
| muon | 0.02 | 4.9547 | 2.278 | 7.794 |
| muon | 0.04 | 4.9935 | 2.301 | 7.855 |
best adamw LR: 0.003 (inside the grid)
best muon LR: 0.01 (inside the grid)

## Width 128: AdamW at LR 0.003 vs 0.004, and the rare-word penalty vs Muon
| seed | AdamW lr | AdamW val | Muon val | ratio head | ratio tail | tail penalty |
|---|---|---|---|---|---|---|
| 0 | 0.004 | 4.9869 | 4.8306 | 0.9616 | 0.9699 | +0.0082 |
| 0 | 0.003 | 5.1971 | 4.8306 | 0.9095 | 0.9341 | +0.0246 |
| 1 | 0.004 | 5.1133 | 4.8315 | 0.9358 | 0.9464 | +0.0105 |
| 1 | 0.003 | 4.9402 | 4.8315 | 0.9744 | 0.9792 | +0.0049 |
