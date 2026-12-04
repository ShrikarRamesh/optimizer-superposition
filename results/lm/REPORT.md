## LR sweep (width 256, short runs)
| opt | lr | val loss | head | mid | tail |
|---|---|---|---|---|---|
| adamw | 0.001 | 5.3997 | 2.459 | 5.161 | 8.554 |
| adamw | 0.002 | 5.2924 | 2.419 | 5.076 | 8.358 |
| adamw | 0.004 | 5.2759 | 2.423 | 5.072 | 8.308 |
| muon | 0.01 | 4.9275 | 2.272 | 4.753 | 7.736 |
| muon | 0.02 | 4.9547 | 2.278 | 4.769 | 7.794 |
| muon | 0.04 | 4.9935 | 2.301 | 4.801 | 7.855 |

## Main runs
| width | seed | opt | val loss | head | mid | tail |
|---|---|---|---|---|---|---|
| 128 | 0 | adamw | 4.9869 | 2.346 | 4.861 | 7.730 |
| 128 | 0 | muon | 4.8306 | 2.256 | 4.716 | 7.497 |
| 128 | 1 | adamw | 5.1133 | 2.410 | 4.977 | 7.929 |
| 128 | 1 | muon | 4.8315 | 2.256 | 4.713 | 7.504 |
| 256 | 0 | adamw | 4.7460 | 2.226 | 4.620 | 7.371 |
| 256 | 0 | muon | 4.5563 | 2.125 | 4.446 | 7.077 |
| 256 | 1 | adamw | 4.7663 | 2.234 | 4.650 | 7.392 |
| 256 | 1 | muon | 4.5576 | 2.122 | 4.443 | 7.087 |
| 512 | 0 | adamw | 4.5853 | 2.145 | 4.454 | 7.136 |
| 512 | 0 | muon | 4.3508 | 2.025 | 4.236 | 6.771 |
| 512 | 1 | adamw | 4.6071 | 2.156 | 4.475 | 7.168 |
| 512 | 1 | muon | 4.3542 | 2.025 | 4.239 | 6.779 |

## Muon / AdamW loss ratio per bucket (< 1 = Muon better)
| width | seed | head | mid | tail | tail penalty (tail - head) |
|---|---|---|---|---|---|
| 128 | 0 | 0.9616 | 0.9701 | 0.9699 | +0.0082 |
| 128 | 1 | 0.9358 | 0.9469 | 0.9464 | +0.0105 |
| 256 | 0 | 0.9548 | 0.9622 | 0.9602 | +0.0053 |
| 256 | 1 | 0.9497 | 0.9554 | 0.9587 | +0.0090 |
| 512 | 0 | 0.9441 | 0.9511 | 0.9489 | +0.0048 |
| 512 | 1 | 0.9392 | 0.9471 | 0.9456 | +0.0064 |

## Pre-registered verdicts
H-LM1a (tail penalty > 0 at smallest width 128): PASS (+0.0094)
H-LM1b (tail penalty decreases as width grows): PASS (128: +0.0094, 256: +0.0072, 512: +0.0056)
H-LM2 (Muon tail loss <= AdamW at every width): PASS (128: 0.9581, 256: 0.9594, 512: 0.9472)
[6 width-seed pairs; seeds per width: {128: 2, 256: 2, 512: 2}]

figure: C:\Users\Student\Downloads\toysup_complete\toysup\figures\lm_bucket_ratios.png
