# Mechanism replication (confirmatory)

## alpha=1.0, m=20  (rare = bottom 100 of 200 features; best LR per seed by total loss)

| arm | rare kept | total loss | tail loss | best LRs | LR at grid edge? |
|---|---|---|---|---|---|
| adamw | 76.6 ± 2.8 | 3.180e-04 | 2.491e-04 | [0.001] | no |
| muon | 56.3 ± 4.8 | 3.313e-04 | 3.185e-04 | [0.003, 0.01] | no |
| sgd | 56.4 ± 3.9 | 3.296e-04 | 3.159e-04 | [0.003, 0.01] | no |
| sign | 97.4 ± 1.3 | 3.059e-04 | 1.882e-04 | [0.0003] | no |
| adamw_rot | 63.3 ± 5.7 | 3.291e-04 | 2.969e-04 | [0.001, 0.003] | no |
| sign_rot | 59.8 ± 4.4 | 3.274e-04 | 3.048e-04 | [0.0003, 0.001] | no |

- HR1 AdamW > Muon: 10/10 seeds
- HR2 AdamW > momentum SGD: 10/10 seeds
- HR3 |Muon - SGD| = 0.1 rare features (limit 5)
- HR4 sign-momentum > Muon: 10/10 seeds
- HR5 rotated AdamW > Muon: 8/10 seeds

| schedule | rare kept | total loss |
|---|---|---|
| pure AdamW | 76.6 ± 2.8 | 3.180e-04 |
| AdamW -> Muon at 2% | 68.2 ± 2.7 | 3.202e-04 |
| AdamW -> Muon at 5% | 75.0 ± 2.4 | 3.124e-04 |
| AdamW -> Muon at 10% | 76.0 ± 3.0 | 3.122e-04 |
| AdamW -> Muon at 30% | 76.6 ± 2.8 | 3.134e-04 |
| pure Muon | 56.3 ± 4.8 | 3.313e-04 |

- HS1 switch at 30% keeps >= 90% of AdamW's rare features: 76.6 vs 68.9
- HS2 switch at 2% keeps fewer than at 30%: 68.2 vs 76.6

## alpha=1.5, m=24  (rare = bottom 100 of 200 features; best LR per seed by total loss)

| arm | rare kept | total loss | tail loss | best LRs | LR at grid edge? |
|---|---|---|---|---|---|
| adamw | 88.0 ± 6.2 | 1.386e-05 | 9.719e-06 | [0.001, 0.003] | no |
| muon | 74.3 ± 5.2 | 1.544e-05 | 1.361e-05 | [0.003, 0.01] | no |
| sgd | 75.8 ± 5.7 | 1.465e-05 | 1.300e-05 | [0.003, 0.01] | no |
| sign | 72.8 ± 2.5 | 1.547e-05 | 1.325e-05 | [0.0003] | no |
| adamw_rot | 86.8 ± 2.9 | 1.331e-05 | 9.637e-06 | [0.003] | no |
| sign_rot | 78.6 ± 7.4 | 1.450e-05 | 1.215e-05 | [0.0003, 0.001] | no |

- HR1 AdamW > Muon: 10/10 seeds
- HR2 AdamW > momentum SGD: 10/10 seeds
- HR3 |Muon - SGD| = 1.5 rare features (limit 5)
- HR4 sign-momentum > Muon: 4/10 seeds
- HR5 rotated AdamW > Muon: 10/10 seeds

| schedule | rare kept | total loss |
|---|---|---|
| pure AdamW | 88.0 ± 6.2 | 1.386e-05 |
| AdamW -> Muon at 2% | 73.4 ± 3.3 | 1.560e-05 |
| AdamW -> Muon at 5% | 77.7 ± 5.3 | 1.483e-05 |
| AdamW -> Muon at 10% | 82.6 ± 4.4 | 1.428e-05 |
| AdamW -> Muon at 30% | 87.9 ± 6.1 | 1.370e-05 |
| pure Muon | 74.3 ± 5.2 | 1.544e-05 |

- HS1 switch at 30% keeps >= 90% of AdamW's rare features: 87.9 vs 79.2
- HS2 switch at 2% keeps fewer than at 30%: 73.4 vs 87.9

## alpha=1.5, m=20  (rare = bottom 100 of 200 features; best LR per seed by total loss)

| arm | rare kept | total loss | tail loss | best LRs | LR at grid edge? |
|---|---|---|---|---|---|
| adamw | 62.3 ± 4.1 | 2.316e-05 | 1.967e-05 | [0.001] | no |
| muon | 35.0 ± 6.7 | 2.819e-05 | 2.938e-05 | [0.003, 0.01] | no |
| sgd | 35.2 ± 9.0 | 2.624e-05 | 2.876e-05 | [0.003, 0.01, 0.03] | no |
| sign | 47.2 ± 3.8 | 2.409e-05 | 2.292e-05 | [0.0003] | no |
| adamw_rot | 52.0 ± 4.2 | 2.367e-05 | 2.297e-05 | [0.003] | no |
| sign_rot | 41.0 ± 3.6 | 2.562e-05 | 2.609e-05 | [0.0003, 0.001] | no |

- HR1 AdamW > Muon: 10/10 seeds
- HR2 AdamW > momentum SGD: 10/10 seeds
- HR3 |Muon - SGD| = 0.2 rare features (limit 5)
- HR4 sign-momentum > Muon: 10/10 seeds
- HR5 rotated AdamW > Muon: 10/10 seeds

| schedule | rare kept | total loss |
|---|---|---|
| pure AdamW | 62.3 ± 4.1 | 2.316e-05 |
| AdamW -> Muon at 2% | 38.6 ± 4.3 | 2.626e-05 |
| AdamW -> Muon at 5% | 47.4 ± 5.2 | 2.413e-05 |
| AdamW -> Muon at 10% | 56.1 ± 4.9 | 2.294e-05 |
| AdamW -> Muon at 30% | 62.2 ± 4.2 | 2.262e-05 |
| pure Muon | 35.0 ± 6.7 | 2.819e-05 |

- HS1 switch at 30% keeps >= 90% of AdamW's rare features: 62.2 vs 56.1
- HS2 switch at 2% keeps fewer than at 30%: 38.6 vs 62.2

## Pre-registered verdicts (each must hold in every config)

- HR1 AdamW keeps more rare features than Muon: PASS (3/3 configs)
- HR2 AdamW keeps more than momentum SGD: PASS (3/3 configs)
- HR3 Muon ~ momentum SGD (spectral flattening is not the cause): PASS (3/3 configs)
- HR4 sign-momentum keeps more than Muon (element-wise normalization protects): FAIL (2/3 configs)
- HR5 rotated AdamW still keeps more than Muon (not just basis alignment): PASS (3/3 configs)
- HS1 AdamW->Muon at 30% keeps >= 90% of AdamW's rare features: PASS (3/3 configs)
- HS2 switching at 2% loses more than at 30% (early lock-in): PASS (3/3 configs)

[3/3 configs finished, 10 seeds each]
