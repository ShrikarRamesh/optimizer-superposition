<div align="center">

<img src="docs/assets/banner.svg" alt="How Many Rare Features Survive? AdamW and Muon Under Superposition" width="100%"/>

<br/>

![python](https://img.shields.io/badge/python-3.10--3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pytorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![prereg](https://img.shields.io/badge/hypothesis%20log-failures%20included-3fb950?style=for-the-badge)
![status](https://img.shields.io/badge/status-preprint%20in%20prep-f0883e?style=for-the-badge)
![views](https://hits.sh/github.com/ShrikarRamesh/optimizer-superposition.svg?style=for-the-badge&label=views&color=a371f7)

**Shrikar Ramesh** · RNS Institute of Technology, Bengaluru

[Paper (arXiv, soon)](#-paper) · [Key results](#-key-results) · [Reproduce](#-reproduce-it) · [Hypothesis log](HYPOTHESES.md)

</div>

---

## ⚡ The one-paragraph version

A neural network stores more features than it has dimensions by packing them into overlapping directions: **superposition**. When capacity runs out, *something has to be dropped*. This repo shows that **the optimizer changes how many rare features get kept**. In a toy superposition model, **AdamW keeps more rare features than Muon** (counted, not identified), in 39 of 40 seed comparisons (40 of 40 when the learning rate is picked by tail loss) in the confirmatory capacity sweep. The gap holds against momentum SGD, rotated bases and per-seed best learning rates. It is a **capacity-window effect**: it exists only between "everything fits" and "nothing fits". The choice is **largely made in the first 10–30 % of training**, and switching AdamW → Muon late costs little. In small language models there is a **small tilt** of the same sign at widths 128 and 256 (4/4 runs, pre-registered control with matched embedding LR, see `results/lm/EMBCHECK.md`), about zero at width 512; two seeds per width.

Every hypothesis was written in a self-kept log before its run (not an external registry). The ones that failed are reported too.

<div align="center">
<img src="docs/assets/rare_features.gif" width="85%" alt="Rare features kept by optimizer"/>
</div>

## 🔬 Key results

| # | Finding | Evidence |
|---|---|---|
| 1 | **AdamW keeps more rare features than Muon** (counted, not identified) in contested configurations | 39/40 seeds (LR picked by total loss), 40/40 (LR picked by tail loss); gap −15 to −28 pp |
| 2 | **Muon needs ~9–14 % more width** to represent half of the rare features | capacity sweep, fresh seeds (Exp 5) |
| 3 | **Muon ≈ normalized momentum SGD** in rare features kept, so the loss is **not** due to Muon's spectral flattening; what protects rare features in AdamW is still unexplained | mechanism replication, 10 seeds |
| 4 | **Rotating the basis shrinks AdamW's lead at two of three configs but does not remove it** | rotated-AdamW arm |
| 5 | **Sign updates alone are not enough** | sign-momentum arm |
| 6 | **The choice is largely made early**: a late AdamW → Muon switch keeps most of AdamW's rare features; a 2 % switch loses many | switch at 2 / 5 / 10 / 30 % of training |
| 7 | **Language models: small tilt, survives the embedding-LR control** | 4-layer GPT, 3 widths, 2 seeds; tail penalty +0.009 to +0.028 at widths 128/256 (4/4), ≈0 at 512; size depends on the AdamW baseline |

<div align="center">
<img src="docs/assets/switch.gif" width="85%" alt="Switching AdamW to Muon"/>
</div>

<details>
<summary><b>📈 All paper figures (click)</b></summary>

| | |
|---|---|
| <img src="docs/assets/fig1_capacity.png"/> | <img src="docs/assets/fig2_reversal.png"/> |
| <img src="docs/assets/fig3_switch.png"/> | <img src="docs/assets/fig4_mechanism.png"/> |
| <img src="docs/assets/fig5_lm.png"/> | |

</details>

### Honest limits

- Toy results are strong; the **language-model effect is small** (about 1–3 pp of relative loss at widths 128/256, ≈0 at 512), rests on two seeds per width and depends on the AdamW baseline.
- The exact AdamW ingredient behind the effect is still **open**.
- The AdamW → Muon switch is a **compromise**, not a free win: it keeps 27–88 % of Muon's LM gain.
- Hypotheses that **failed** (H-LM1b, H-SW1, HR4, H5b at the onset boundary) are in [`HYPOTHESES.md`](HYPOTHESES.md) next to the ones that passed.

## 🧪 The setup in 20 seconds

| | |
|---|---|
| **Toy model** | `x' = ReLU(WᵀWx + b)`, n = 200 features, power-law activation `pᵢ = 0.25·(i+1)^−α`, hidden width m. "Rare" = bottom 100 features; "kept" = column norm > 0.5 |
| **Optimizers** | AdamW · Muon (Nesterov 0.95, 5 Newton–Schulz iterations) · normalized momentum SGD · sign-momentum · rotated variants |
| **Fair comparison** | each optimizer at its **per-seed best LR**; a configuration is *contested* when the pooled kept fraction is in [0.15, 0.85] |
| **LM check** | 4-layer GPT, d = 128 / 256 / 512 (7.3M / 16.1M / 38.6M params), 100M FineWeb tokens, 6103 steps, bf16 |

## 🚀 Reproduce it

> ### ⚠️ FineWeb is **not** included in this repo
> The language-model experiments train on **FineWeb (GPT-2 tokens)**, about 100M tokens (~400 MB). **I do not redistribute it.** The script downloads it for you from Hugging Face ([`kjj0/fineweb10B-gpt2`](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2)) into `data_fineweb/`, which is git-ignored. The toy experiments need **no data at all**.

### 1 · Setup

**Windows + NVIDIA GPU** (what the paper used: RTX 4070 Ti)
```bat
setup.bat
```
It detects your driver's CUDA version, builds `.venv`, installs the matching CUDA PyTorch, freezes `requirements-lock.txt`, then runs `check_env.py` (GPU correctness test + speed benchmark).

**Linux / macOS**
```bash
bash setup_linux.sh
source .venv/bin/activate
python check_env.py
```

### 2 · Toy experiments (no data, CPU is fine for the mechanism part)

```bash
bash run_all.sh quick          # 1-minute smoke test   (Windows: run_all.bat quick)
bash run_all.sh                # Exps 1-4              (Windows: run_all.bat)
python exp5_capacity.py        # Exp 5: capacity sweep (hypotheses logged beforehand) (Windows: run_exp5.bat)
bash run_mech_rep.sh           # mechanism replication + AdamW→Muon switch (Windows: run_mech_rep.bat)
```
Everything is **resumable**: rerun the same command and finished runs are skipped.

### 3 · Language-model experiments

```bash
python lm.py download          # fetches FineWeb from Hugging Face (~400 MB)
python lm.py sweep             # LR sweep
python lm.py seeds             # main runs
python lm.py lrcheck           # best-LR edge check
python lm.py final             # AdamW 0.003 control + AdamW→Muon switch at 30 %
python lm.py embcheck          # Muon with embeddings at 3e-3 (embedding-LR control) -> results/lm/EMBCHECK.md
python lm.py report            # tables
```
No data or GPU handy? `python lm.py download --synthetic` followed by any stage with `--synthetic` runs a tiny smoke test.

| Stage | What it does | Time on RTX 4070 Ti |
|---|---|---|
| each LM run | one training run | ~10–18 min |
| `final` | 10 runs: LR control + switch | ~2.5 h |
| toy Exps 1–5 | everything else | minutes to a couple of hours |

## 📂 Map of the repo

```
toy_superposition.py   core toy model + optimizers (AdamW, Muon, SGD, sign, rotated)
exp2_tail.py           head vs tail features under a power law
exp3_assoc_memory.py   positive control: Muon wins on rare items (convex setting)
exp4_robustness.py     10 seeds · 3 sizes · 4 alphas · 2 LR-selection rules
exp5_capacity.py       confirmatory capacity sweep (hypotheses logged beforehand)
mech.py, mech_rep.py   mechanism arms + replication + AdamW→Muon switch
lm.py, lm_report.py    4-layer GPT on FineWeb, frequency-bucket losses
HYPOTHESES.md          self-kept log of hypotheses, written before each run; one file I edit, see the git history
docs/assets/           figures and animations
```

## 🧾 Hypothesis log

[`HYPOTHESES.md`](HYPOTHESES.md) is a **self-kept log (one file I edit; see the git history)**: hypotheses and decision rules were written before the corresponding run and results appended after. It is **not an external registry**, and its dates are the author's own records, not independent timestamps. Where a hypothesis failed, it says so.

## 📄 Paper

*How Many Rare Features Survive? AdamW and Muon Under Superposition.* Shrikar Ramesh. **arXiv link coming.**

```bibtex
@misc{ramesh2026features,
  title  = {How Many Rare Features Survive? AdamW and Muon Under Superposition},
  author = {Ramesh, Shrikar},
  year   = {2026},
  note   = {Preprint}
}
```

## 🙏 Acknowledgements

Data: FineWeb tokens pre-tokenized by the modded-nanogpt project (`kjj0/fineweb10B-gpt2`). Muon follows the public Newton–Schulz implementation. Code and drafting were done with an AI assistant (Claude, Anthropic); every experiment was chosen, run, and checked by the author.

<div align="center">

<sub>If this saved you a few GPU-hours, ⭐ the repo.</sub>

</div>