# Embedding-LR control (pre-registered in HYPOTHESES.md, 'Embedding-LR control')

Muon: matrix lr 0.01, embeddings/norms AdamW lr 0.003. Baseline: pure AdamW lr 0.003, same width and seed.
Table 1 = the old Muon run (`main_d{d}_muon_s{seed}`, embeddings/norms at 0.004) against the same AdamW baseline.

| width | seed | AdamW val | Muon val | r_HEAD | r_MID | r_TAIL | tail penalty | Table 1 penalty | change |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 0 | 5.1971 | 4.8343 | 0.9078 | 0.9320 | 0.9359 | +0.0281 | +0.0246 | +0.0036 |
| 128 | 1 | 4.9402 | 4.8302 | 0.9692 | 0.9771 | 0.9807 | +0.0115 | +0.0049 | +0.0067 |
| 256 | 0 | 4.7221 | 4.5641 | 0.9596 | 0.9674 | 0.9681 | +0.0085 | +0.0073 | +0.0012 |
| 256 | 1 | 4.7308 | 4.5583 | 0.9534 | 0.9640 | 0.9663 | +0.0129 | +0.0107 | +0.0022 |
| 512 | 0 | 4.5266 | 4.3633 | 0.9631 | 0.9660 | 0.9629 | -0.0002 | +0.0013 | -0.0015 |
| 512 | 1 | 4.5273 | 4.3547 | 0.9621 | 0.9638 | 0.9606 | -0.0015 | -0.0024 | +0.0008 |

Verdicts:
- H-EMB1 tail penalty > 0 in all 4 runs (widths 128, 256): PASS (4/4 positive: d128 s0 +0.0281, d128 s1 +0.0115, d256 s0 +0.0085, d256 s1 +0.0129)
- H-EMB2 mean tail penalty at width 128 >= +0.003: PASS (+0.0198)

Decision rule: H-EMB1 passes, so the embedding-LR mismatch does not explain the tilt at widths 128 and 256.

Width 512 is reported with no hypothesis.

Also reported, not hypotheses: r_MID and the change in penalty versus Table 1 (columns above).
