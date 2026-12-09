# Pre-registered hypotheses — Muon vs AdamW, superposition

Rule: each block below was written BEFORE running the experiment it describes. Results are
appended underneath, never edited into the hypothesis.

---
## Exp 1 — classic toy model (written 2026-12-02, before running)
Setup: n=20, m=5, x' = ReLU(W^T W x + b), importance 0.9^i, sparsity S in {0,...,0.999},
best LR per optimizer, 3 seeds, compared at matched loss.
- H1: Muon -> MORE superposition (more features, lower dims/feature, more interference).
- H2: Muon -> LESS interference.
- H0: no difference at matched loss.
Decision rule: a difference counts only if same direction in all 3 seeds at >= 3 sparsity levels.

**Result (CPU, 2026-12-02): H0.** Same loss, same geometry at every sparsity.

---
## Exp 2 — power-law feature frequency (written after Exp 1, before running)
n=40, m=10, uniform importance, p_i = 0.25 (i+1)^-alpha, alpha in {0,1,1.5}, budgets
T in {1k,3k,10k}, best LR per (opt, T, seed). Head = top 25%, tail = bottom 50%.
- H-tail: Muon represents MORE tail features / LOWER tail loss (as in associative-memory
  papers); gap shrinks with T; no gap at alpha=0.
Rule: same direction in all 3 seeds for >= 2 of 3 budgets at alpha>0, and absent at alpha=0.

**Result (CPU): H-tail falsified in the OPPOSITE direction.** At alpha=1.5 Muon has lower head
loss and higher tail loss in 3/3 seeds at every budget; alpha=0 control shows no tail effect.
**Exp 2b control (matched bias LR, swept):** at T=10k effect holds 3/3 seeds at all 3 bias LRs;
mixed at T=3k. Muon/AdamW per-feature loss: 0.85 (head), 1.28 (tail). Tail effect is driven by
Muon dropping ~1-2 more rare features entirely.

---
## Exp 3 — associative-memory POSITIVE CONTROL (written before the full run)
Linear associative memory, CE loss, item frequency p_i ∝ (i+1)^-alpha, fixed budgets.
Note: this problem is convex in W, so the optimizer can only change speed, not the optimum.
- H-pos: at alpha in {0.5, 1.0} and T <= 1000, Muon has higher tail accuracy than AdamW in
  3/3 seeds for both (N, d) configs (reproducing Wang et al., 2025).
Disclosure: a 2-seed CPU sanity check (N=512, d=64, T=1000) already showed this
(tail acc Muon 1.00 vs AdamW 0.48-0.88), which is why the grids were widened.
If H-pos fails on the full run: do not trust Exp 2/4 until the discrepancy is explained.

---
## Exp 4 — robustness of the Exp 2 effect (written before running)
10 seeds; n in {40,100,200}; m in {10,20}; alpha in {1.0,1.25,1.5,2.0}; T=10k; bias LR 3e-3 for
both; LR chosen by total loss AND by tail loss. Also Muon momentum 0.9 (Exp 4b).
- H-rev (the Exp 2 effect is real): at alpha >= 1.25, Muon tail loss > AdamW tail loss in
  >= 8/10 seeds, in >= 4 of 6 (n, m) configs, under BOTH LR-selection criteria.
- Partial: holds only under total-loss LR selection -> likely an LR-selection artifact.
- Null: fails -> Exp 2 was small-model noise; write it up as a negative result or pivot.

---
# RESULTS — full GPU run (RTX 4070 Ti, 2026-12-02)

**Exp 1 (GPU replication):** H0 again. Same geometry at every sparsity.
**Exp 2b (GPU replication):** at T=10k Muon tail worse in 3/3, 3/3, 2/3 seeds (bias LR 1e-3, 3e-3, 1e-2);
mixed at T=3k. Consistent with the CPU pilot.

**Exp 3 (positive control): H-pos NOT met as written** — but for a design reason, not a reversal.
- N=512 saturates: both optimizers hit ~100% tail accuracy by T=1000 at alpha<=1 (ties count as "not better").
- N=1024, d=64 is capacity-starved: both stay near 0-15% tail accuracy at every setting (floor).
- In every cell that is neither saturated nor at the floor, Muon wins on the tail in 3/3 seeds:
  alpha=1.0/T=300 (0.68 vs 0.995), alpha=1.5 at T=300/1000/3000 (0.22 vs 0.44, 0.56 vs 0.95, 0.95 vs 1.00).
  Muon is never meaningfully worse. => Published direction reproduced; my pre-registered cells were badly chosen.

**Exp 4: H-rev NOT met as written.** Configs where Muon tail loss is worse in >=8/10 seeds at >=2 of the 3
alphas >= 1.25: (40,10), (100,10), (200,20) = 3 of 6 under both LR criteria (needed 4); at ALL three alphas: 0 of 6.
Not an LR-selection artifact (same under both criteria) and not momentum-specific (Exp 4b matches).

**Exploratory (post-hoc, NOT confirmatory) — analyze_contested.py:** grouping configs by the fraction of rare
features AdamW represents:
- contested (10-90%): Muon represents FEWER rare features in 70/80 seeds (more in 6), mean -14.7% of the tail
  (by-tail LR: 73/80, -16.8%; momentum 0.9: 72/80 and 75/80).
- saturated (>90%): -1.2% of tail; floor (<10%): -0.6%.
Lesson from both Exp 3 and Exp 4: optimizer effects only exist between floor and ceiling. Caveat: "contested"
was defined using AdamW's own value (selection bias risk) and chosen after seeing data -> must be confirmed (Exp 5).

---
## Exp 5 — CONFIRMATORY test of the contested-regime hypothesis (written 2026-12-02, before running)
Fresh seeds 100-109 and fresh data stream (data_seed=8), never used before.
n=200; capacity m in {6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64}; alpha in {1.0, 1.5}; T=10k; bias LR 3e-3;
best LR chosen by total loss AND by tail loss; Muon momentum 0.95.
Contestedness is defined optimizer-neutrally: q = pooled tail-representation fraction (both optimizers, all seeds,
by-total LR criterion).
- H5a (effect where contested): in EVERY config with q in [0.15, 0.85], Muon represents fewer rare features than
  AdamW in >= 8/10 seeds, under BOTH LR criteria.
- H5b (no effect outside): in configs with q > 0.95 or q < 0.05, |mean Muon - AdamW| < 3% of the tail.
- H5c (loss agrees): in contested configs, mean Muon/AdamW tail-loss ratio > 1.
Verdict: H5 confirmed only if H5a AND H5b hold. If H5a fails in any contested config, report it as is.

**Exp 5 RESULT (RTX 4070 Ti, 2026-12-02): H5 NOT CONFIRMED as written.**
- H5a PASS (4/4): every contested config (q in [0.15,0.85]) shows Muon representing fewer rare features in
  9-10/10 seeds (by-total LR) and 10/10 (by-tail LR): 39/40 and 40/40 seed-comparisons. Effect sizes -15.2%,
  -17.6% (alpha=1.0, m=16, 20) and -28.0%, -16.2% (alpha=1.5, m=20, 24) of the rare features.
- H5c PASS (4/4): tail-loss ratio Muon/AdamW 1.13-1.57 in contested configs.
- H5b FAIL (14/15): one "outside" config (alpha=1.5, m=14, q=0.02) showed -3.3% (threshold 3%).
  The effect switches on as soon as rare features start to become representable: q=0.02 is already the
  onset. The pre-registered q<0.05 boundary was set too close to the contested regime.
- Configs between the bands (q=0.07-0.09 and 0.80-0.91) also show the effect (10/10 seeds at three of four).
- Not pre-registered, noted for follow-up: at full saturation (m=48, 64; alpha=1.5) all rare features are
  represented by both optimizers, but Muon's tail LOSS is still higher (ratio 1.04-1.06; worse in 9/10 and
  8/10 seeds). The count effect vanishes; a small quality effect may remain.
Summary: the predicted effect is confirmed where predicted, with fresh seeds and data; the predicted
absence of the effect failed at the onset boundary by 0.3 percentage points. Report both.

---
## Transformer phase (lm.py) — written 2026-12-03, before any real-data run
Setup: GPT (4 layers, widths d in {128, 256, 512}), FineWeb GPT-2 tokens, 100M training tokens, seq 512.
Arms differ ONLY in the optimizer of attention/MLP weight matrices (AdamW vs Muon); embeddings, norms use AdamW
with the same LR in both arms; no weight decay. LRs from a 3x3 sweep at d=256 (25M tokens).
Token buckets HEAD/MID/TAIL = types covering the 1st/2nd/3rd third of token occurrences in the train shard.
Metric: r_b = Muon val loss / AdamW val loss in bucket b. Tail penalty P(d) = r_TAIL - r_HEAD.
- H-LM1a (toy effect transfers): P(128) > 0 — Muon is relatively worse on rare tokens at the smallest width.
- H-LM1b: P(d) decreases as width grows (128 -> 256 -> 512) — the penalty is a capacity effect.
- H-LM2 (competing prediction, from Wang et al. 2025 / arXiv 2605.21803): r_TAIL <= 1 at every width.
Stage 2 = 1 seed (provisional). Final verdict needs stage 3 (seed 1): a hypothesis passes only if it passes
for both seeds separately.
Reading: LM1a+b pass -> toy mechanism transfers to LMs. LM2 passes and LM1 fails -> the literature view holds
at this scale and the toy effect does not transfer (report as a limit of the toy result).
Caveat: rare TOKENS are a proxy for rare FEATURES; small models (4 layers); single dataset.

---
# MECHANISM — exploratory, NOT pre-registered (mech.py, mech_frontier.py; CPU, 2026-12-03)
Config: n=200, m=20, alpha=1.5 (contested), 5 fresh seeds (200-204), fresh data (data_seed=9), 10k steps.
1. Timing (M1, M2, M2b): rare features are allocated in the first ~2-10% of training and the set then freezes
   (Muon's represented set is final by step ~1000, AdamW's by ~2250). Switching AdamW->Muon at 2% gives Muon's
   result (36.4 vs 33.6 kept); at 5% 46.6, 10% 52.6, 30% = pure AdamW (58.8). Muon->AdamW never recovers them
   (31.8-38.0). Late-stage Muon is harmless (AdamW->Muon@30% slightly improves total loss).
2. Not spectral flattening (M3): U S^p V^T for p = 0 (exact Muon), .25, .5, .75, 1 (normalized momentum SGD)
   all keep ~33-37 rare features. Muon behaves like momentum SGD here.
3. Mostly not basis alignment (M4): rotating features away from parameter coordinates (W = V R^T) moves AdamW
   only from 58.8 to 53.4; Muon is exactly invariant (reproduced bit-for-bit: implementation check).
4. Element-wise normalization is the main protective ingredient (M5): sign-momentum keeps 48.0 at its best-total
   LR (62.6 at a slightly smaller LR with similar total loss), 44.8 when rotated.
5. Frontier (rare loss vs total loss, all optimizers x LRs): element-wise-normalized optimizers (AdamW, sign)
   dominate; at matched total loss ~2.9e-5, sign-momentum rare loss 2.6e-5 vs momentum SGD 3.0e-5, Muon 3.1e-5.
REVISED CLAIM (to be confirmed): in superposition with capacity competition, element-wise-normalized optimizers
(Adam, sign) keep rare features that gradient-geometry-preserving optimizers (SGD, Muon) lose, during early
feature allocation. Muon's spectral balancing does not help here - the opposite of associative memory (Exp 3).
Open: why element-wise normalization protects rare features here but Adam LOSES to Muon on the tail in
associative memory. Caveats: one config, 5 seeds; tail_rep is LR-sensitive, so compare at matched total loss.
Next confirmatory test (pre-register before running): repeat M3/M4/M5 + frontier at 3 contested configs, 10 seeds.

---
## LR check for the transformer runs (written 2026-12-03, before running lm.py lrcheck)
Why: in the width-256 sweep both best LRs sat at the grid edge (AdamW 0.004 = top, Muon 0.01 = bottom), and AdamW
at 0.004 swung 0.126 in val loss between seeds at width 128 (Muon: 0.001).
A) Extend the sweep: AdamW 0.003 and 0.008, Muon 0.005 (width 256, 25M tokens, seed 0).
B) AdamW at LR 0.003 at width 128, seeds 0 and 1 (100M tokens), compared with the existing Muon runs.
Decision rules:
- If the sweep's best LR moves for either optimizer, report it, and treat the main-run comparison as provisional
  until the main runs are repeated at the new LRs.
- The width-128 rare-word tilt (tail penalty > 0) counts as robust to the AdamW LR only if it stays > 0 in BOTH
  seeds with AdamW at whichever of 0.003 / 0.004 gives the lower val loss for that seed.

---
## Mechanism replication + AdamW-then-Muon schedule (mech_rep.py) — written 2026-12-04, BEFORE running
Why: the mechanism results above are exploratory (one config, 5 seeds). This is the confirmatory repeat.
Configs (contested in Exp 5): (alpha 1.0, m 20), (alpha 1.5, m 24), (alpha 1.5, m 20 = the original config).
n=200, 10k steps, 10 FRESH seeds (300-309), FRESH data stream (data_seed=10). Rare = bottom 100 features;
"kept" = column norm > 0.5. Each arm: LR grid x 10 seeds, best LR per seed chosen by TOTAL loss (never by rare loss).
Arms: adamw, muon, sgd (U S^1 V^T = normalized Nesterov momentum SGD, same as mech.py p=1), sign (sign-momentum),
adamw_rot, sign_rot (W = V R^T, Haar-random R). Grids: AdamW 3e-4..3e-3, Muon 3e-3..3e-2, SGD 1e-3..3e-2,
sign 1e-4..3e-3. Schedule arms: AdamW then Muon (fresh Muon state, cosine schedule continues) switching at
2/5/10/30% of training, each seed using its own best pure-AdamW and pure-Muon LRs.
Hypotheses — each must hold in EVERY config ("wins" = strictly more rare features kept, paired by seed):
- HR1: AdamW > Muon in >= 8/10 seeds.
- HR2: AdamW > momentum SGD in >= 8/10 seeds.
- HR3 (spectral flattening is not the cause): |mean kept Muon - mean kept SGD| <= 5 features (5% of the tail).
- HR4 (element-wise normalization protects): sign-momentum > Muon in >= 8/10 seeds.
- HR5 (not just basis alignment): rotated AdamW > Muon in >= 8/10 seeds.
- HS1 (late switch is safe): AdamW->Muon at 30% keeps >= 90% of pure AdamW's mean rare features kept.
- HS2 (early lock-in): AdamW->Muon at 2% keeps fewer rare features (mean) than at 30%.
Reading: HR1+HR2+HR3+HR4 pass -> the revised claim (element-wise normalization, not spectral flattening, protects
rare features under capacity competition) is confirmed. HR5 is secondary. If a best LR sits at a grid edge,
the report flags it and that arm's comparison is provisional. Total and rare-feature loss for every arm x LR are
reported too (frontier figure), as a descriptive check that no conclusion depends only on the 0.5 threshold.

---
## Final runs (run_final.bat) — written 2026-12-04, BEFORE running
### A) Toy LR-grid extension (mech_rep.py extend)
Why: in the mechanism replication some seeds' best LR sat at a grid edge (Muon 0.003 = bottom; AdamW and rotated
AdamW 0.003 = top; momentum SGD 0.03 = top). Add one LR past each edge: Muon 0.001, AdamW 0.01, rotated AdamW 0.01,
momentum SGD 0.1, same seeds/data. HR1-HR5 are re-judged on the extended grids (best LR per seed by total loss),
by the same rules; that re-judgement is the final verdict. HS1/HS2 keep the switch runs as they are; if a seed's
best AdamW or Muon LR changes, the report says so.
### B) LM: AdamW at its new best LR (0.003) for widths 256 and 512, both seeds
The LR check moved AdamW's best LR from 0.004 to 0.003. Following the rule above, the main comparison is redone
with AdamW = the better of 0.003 / 0.004 (lower val loss) for EACH width and seed. H-LM1a must pass in BOTH seeds
at width 128; H-LM1b and H-LM2 use the seed means. These re-judged verdicts replace the earlier ones.
### C) LM: AdamW -> Muon switch at 30% of training (widths 128/256/512, seeds 0 and 1)
Setup: AdamW on all parameters (LR 0.003) until 30% of steps; then the attention/MLP matrices move to Muon
(LR 0.01, fresh momentum), embeddings/norms stay on the same AdamW. LR schedule unchanged. The first 30% is the
same computation as the AdamW-0.003 run with the same seed, so the switch is compared with THAT run.
- H-SW1 (the switch avoids Muon's rare-word tilt): the switch's tail penalty (r_TAIL - r_HEAD vs AdamW 0.003) is
  smaller than Muon's tail penalty vs the same AdamW run, at every width and seed (6/6).
- H-SW2 (the switch still gains from Muon): switch val loss < AdamW-0.003 val loss at every width and seed (6/6).
Descriptive: share of Muon's val-loss gain the switch keeps = (AdamW - switch) / (AdamW - Muon).
Caveat: Muon's runs used AdamW LR 0.004 for embeddings/norms, the switch uses 0.003; reported, not corrected.

## Embedding-LR control (written 2026-12-09 13:38 IST, BEFORE the runs)

Problem: in the Table 1 Muon runs, embeddings and norms used AdamW at lr 0.004; the AdamW baseline is the lr 0.003 run in 5 of 6 pairs. The arms differ in embedding LR.

Disclosure: the pass threshold and the decision rule below were set after the Step 0a numbers had been seen. At width 128 seed 0, AdamW 0.003 is a poor run (loss about 5.20), which inflates that pair's penalty; the penalty against the better baseline (AdamW 0.004) is also reported.

Runs: Muon (matrix lr 0.01, as before) with AdamW lr 0.003 on embeddings and norms, widths 128 and 256 first (4 runs, seeds 0 and 1), then width 512 (2 runs, optional). Baseline for every pair: pure AdamW at lr 0.003, same width and seed. Statistic: tail penalty r_TAIL - r_HEAD, as before.

H-EMB1: the tail penalty is positive in every one of the 4 runs at widths 128 and 256.
H-EMB2: the mean tail penalty at width 128 is at least +0.003.
Decision rule: if H-EMB1 passes, the embedding-LR mismatch does not explain the tilt at those widths. If 2 or 3 of 4 are positive, call the tilt inconclusive. If 0 or 1 of 4 are positive, the tilt in Table 1 is attributed to the mismatch and the paper's language-model claim is withdrawn.
Width 512 is reported either way, with no hypothesis (against the 3e-3 baseline its penalty was near zero; against 4e-3 it is reported as positive, so no direction is predicted).
Note: the matched-baseline comparison against AdamW 0.004 (Step 0) was suggested by a reviewer and computed before these runs; it is reported as exploratory.
Also reported, not hypotheses: the ratio r_MID, and the size of the change in the penalty compared with Table 1.
