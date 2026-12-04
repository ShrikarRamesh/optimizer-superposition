dyn adamw: rare features represented peak 58.8 at step 3000, final 58.8; final tail loss 2.115e-05, total 2.484e-05
dyn muon: rare features represented peak 33.8 at step 1000, final 33.6; final tail loss 3.112e-05, total 2.959e-05

| run | rare feats represented (of 100) | tail loss | total loss |
|---|---|---|---|
| adamw (pure) | 58.8 ± 4.9 | 2.115e-05 | 2.484e-05 |
| muon (pure) | 33.6 ± 3.3 | 3.112e-05 | 2.959e-05 |
| adamw->muon@0.02 | 36.4 ± 1.9 | 3.003e-05 | 2.828e-05 |
| muon->adamw@0.02 | 38.0 ± 6.4 | 3.043e-05 | 3.123e-05 |
| adamw->muon@0.05 | 46.6 ± 4.7 | 2.520e-05 | 2.557e-05 |
| muon->adamw@0.05 | 31.8 ± 4.0 | 3.187e-05 | 3.045e-05 |
| adamw->muon@0.1 | 52.6 ± 3.1 | 2.287e-05 | 2.476e-05 |
| muon->adamw@0.1 | 33.6 ± 3.3 | 3.133e-05 | 3.005e-05 |
| adamw->muon@0.3 | 58.8 ± 4.9 | 2.067e-05 | 2.414e-05 |
| muon->adamw@0.3 | 33.6 ± 3.3 | 3.121e-05 | 2.972e-05 |
| adamw->muon@0.7 | 58.8 ± 4.9 | 2.098e-05 | 2.471e-05 |
| muon->adamw@0.7 | 33.6 ± 3.3 | 3.112e-05 | 2.959e-05 |

| p (0=Muon, 1=momentum SGD) | rare feats represented | tail loss | total loss | best LRs |
|---|---|---|---|---|
| 0.0 | 37.0 ± 7.2 | 2.935e-05 | 2.938e-05 | [0.003, 0.01] |
| 0.25 | 32.8 ± 2.6 | 3.142e-05 | 2.889e-05 | [0.01] |
| 0.5 | 34.8 ± 2.9 | 3.054e-05 | 2.870e-05 | [0.003, 0.01] |
| 0.75 | 34.0 ± 1.1 | 3.108e-05 | 2.859e-05 | [0.01] |
| 1.0 | 32.8 ± 2.6 | 3.093e-05 | 2.776e-05 | [0.01, 0.03] |

| optimizer | rare feats kept (best LR per seed) |
|---|---|
| AdamW | 58.8 ± 4.9  [54, 64, 63, 52, 61] |
| AdamW, rotated basis | 53.4 ± 4.4  [47, 54, 59, 57, 50] |
| sign-momentum | 48.0 ± 4.6  [42, 55, 51, 45, 47] |
| sign-momentum, rotated | 44.8 ± 5.7  [35, 43, 47, 47, 52] |
| Muon | 33.6 ± 3.3  [28, 34, 35, 38, 33] |
| Muon, rotated (must = Muon) | 33.6 ± 3.3  [28, 34, 35, 38, 33] |
| momentum SGD (p=1) | 32.8 ± 2.6  [28, 33, 33, 35, 35] |
