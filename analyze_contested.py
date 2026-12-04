"""Exploratory (post-hoc) analysis of Exp 4: effect vs how 'contested' the rare features are.
x = AdamW's tail-representation fraction (config mean); y = Muon - AdamW tail features represented (% of tail)."""
import argparse, glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "results"))
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "figures" / "exp4_contested.png"))
args = ap.parse_args()

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
marks = {(40, 10): "o", (40, 20): "s", (100, 10): "^", (100, 20): "v", (200, 10): "D", (200, 20): "P"}
for ax, crit in zip(axes, ["by_total", "by_tail"]):
    for tag, face in [("exp4", "black"), ("exp4_mom0.9", "white")]:
        for p in sorted(glob.glob(f"{args.results}/{tag}/*.json")):
            r = json.load(open(p)); nt = r["n"] - r["n"] // 2
            A, U = r["adamw"][crit], r["muon"][crit]
            fa = np.mean([a["tail_rep"] for a in A]) / nt
            d = np.array([u["tail_rep"] - a["tail_rep"] for a, u in zip(A, U)]) / nt * 100
            ax.errorbar(fa, d.mean(), yerr=d.std(), marker=marks[(r["n"], r["m"])], mfc=face, mec="black",
                        ecolor="0.6", color="black", ms=7, capsize=2, ls="none")
    ax.axhline(0, color="black", lw=.8)
    ax.axvspan(0.1, 0.9, color="0.92", zorder=0)
    ax.set_xlabel("fraction of rare features AdamW represents (config mean)")
    ax.set_title(f"LR selected {crit.replace('_', ' ')}  (shaded = contested regime)", fontsize=10)
axes[0].set_ylabel("Muon - AdamW rare features represented\n(% of rare features; mean ± sd, 10 seeds)")
h = [plt.Line2D([], [], marker=m, ls="none", mfc="0.5", mec="black", label=f"n={k[0]}, m={k[1]}") for k, m in marks.items()]
h += [plt.Line2D([], [], marker="o", ls="none", mfc="black", mec="black", label="Muon momentum 0.95"),
      plt.Line2D([], [], marker="o", ls="none", mfc="white", mec="black", label="Muon momentum 0.9")]
axes[1].legend(handles=h, fontsize=7, loc="lower left")
fig.suptitle("Exp 4 (exploratory): Muon loses rare features only where they compete for capacity", fontsize=11)
Path(args.out).parent.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(args.out, dpi=150); print("wrote", args.out)
