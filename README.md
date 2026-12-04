# toysup — does the optimizer change superposition? (Muon vs AdamW)

Toy-model experiments for the optimizer × interpretability paper. Everything is small
batched PyTorch (no external ML libraries), runs on CUDA if available and CPU otherwise.

## Run on the RTX 4070 Ti (Windows) — 3 steps

1. **Copy this whole `toysup` folder** to the GPU machine (pendrive is fine). Don't copy `.venv`.
2. **Double-click `setup.bat`** (one time, ~5–15 min, mostly downloading PyTorch ~3 GB). It:
   - reads your NVIDIA driver's CUDA version (`nvidia-smi`)
   - finds Python 3.10–3.13 (tries `winget` to install 3.12 if missing)
   - creates `.venv`, installs the **CUDA** build of PyTorch matching your driver
     (newest first, automatic fallback), then numpy/matplotlib
   - freezes exact versions to `requirements-lock.txt`
   - runs `check_env.py`: GPU correctness test + speed benchmark + time estimate
3. **Double-click `run_all.bat`.** Optional first: `run_all.bat quick` in a terminal (1-min smoke test).

`run_all` is **resumable**: finished experiments (and each Exp-4 config) are skipped, so if the
machine reboots, just run it again. Logs go to `logs\`.

Before a long run: set Windows power plan so the PC doesn't sleep (Settings → System → Power →
Screen and sleep → Never), and keep the window open.

## What runs

| Step | Script | Question | Output |
|---|---|---|---|
| Exp 1 | `toy_superposition.py`, `analyze_exp1.py` | Classic toy model: does Muon change superposition at matched loss? | `results/exp1_*`, `figures/exp1_*` |
| Exp 2 | `exp2_tail.py` | Power-law feature frequency: head vs tail features | `results/exp2_tail.json` |
| Exp 2b | `exp2_tail.py --control` | Same, both optimizers with matched bias LR | `results/exp2b_control_bias.json`, `figures/exp2_tail_main.png` |
| Exp 3 | `exp3_assoc_memory.py` | **Positive control**: reproduce "Muon better on rare items" in associative memory | `results/exp3_assoc_memory.json` |
| Exp 4 | `exp4_robustness.py`, `summarize_exp4.py` | Does the Exp 2 reversal hold with 10 seeds, 3 sizes, 4 alphas, 2 LR-selection rules? | `results/exp4/SUMMARY.md`, `figures/exp4_ratios.png` |
| Exp 4b | `--muon-momentum 0.9` | Same, different Muon momentum | `results/exp4_mom0.9/` |
| Exp 4 (exploratory) | `analyze_contested.py` | Effect vs how contested rare features are | `figures/exp4_contested.png` |
| **Exp 5** | `run_exp5.bat` / `exp5_capacity.py` | **Confirmatory, pre-registered:** capacity sweep, fresh seeds | `results/exp5/VERDICT.md`, `figures/exp5_capacity.png` |

Every script also accepts `--device cuda|cpu|auto`, `--quick`, `--force` (re-run even if done).
Pre-registered hypotheses and decision rules: `HYPOTHESES.md` (append results, never edit the hypotheses).

## Mechanism experiments (`mech.py`, CPU is fine)
`python mech.py all` (~1 h on CPU; minutes on the GPU): M1 training dynamics, M2/M2b optimizer switching (when are rare
features lost?), M3 dose-response of spectral flattening (U S^p V^T, p=0 Muon ... p=1 momentum SGD).
M4 rotates features away from parameter coordinates; M5 tests sign-momentum (element-wise normalization only).
Results: `results/mech/REPORT.md`, `figures/mech_*.png`. `python mech_frontier.py` -> rare-vs-total loss frontier.

## Transformer phase (`run_lm.bat`, needs the GPU)
Small GPTs (4 layers, widths 128/256/512) on FineWeb, AdamW vs Muon, loss on frequent vs rare tokens.
Pre-registered predictions are in HYPOTHESES.md.
1. **`run_lm.bat`**: installs `huggingface_hub`, downloads ~400 MB of pre-tokenized FineWeb
   (once), runs a 6-run LR sweep, then the 6 main runs, then writes `results/lm/REPORT.md` + `figures/lm_bucket_ratios.png`.
   The window shows train loss, tokens/s and an ETA for every run. Likely total: 1-2 h on the 4070 Ti;
   it checkpoints every 250 steps, so close it whenever you need to and rerun later.
2. **`run_lm_seed2.bat`** (later): second seed of the main runs. Needed for the final verdict.
If the download fails on the college network: download `fineweb_val_000000.bin` and `fineweb_train_000001.bin`
from huggingface.co/datasets/kjj0/fineweb10B-gpt2 elsewhere and put them in `toysup\data_fineweb\`.

## What to send back
`results\` (all json/md), `figures\`, `logs\`, `requirements-lock.txt`. Small; fits on the pendrive.

## Linux / WSL2 / EC2
`bash setup_linux.sh` then `bash run_all.sh` (or `bash run_all.sh quick`).

## Troubleshooting
- **"CUDA usable: False"** → update the NVIDIA driver, delete `.venv`, run `setup.bat` again.
- **pip download fails on college network** → proxy: open a terminal and run
  `set HTTPS_PROXY=http://<proxy>:<port>` then `setup.bat`; or set up once on a phone hotspot.
- **"running scripts is disabled"** → always launch via the `.bat` files (they bypass the policy for this run only).
- **Python just installed by winget** → close the window and run `setup.bat` again.
- **Out of GPU memory** (shouldn't happen: the largest run uses <1 GB of 12 GB) → close other GPU programs; rerun (it resumes).
