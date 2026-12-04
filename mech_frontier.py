"""Frontier view of the mechanism runs: rare-feature (tail) loss vs total loss, every optimizer x LR (mean of 5 seeds).
Fair comparison = at matched total loss (a lower LR keeps more rare features but under-trains)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent / "results" / "mech"
F = Path(__file__).resolve().parent / "figures"
pts = []  # (label, marker, facecolor, total, tail, tail_rep)
def add(label, mk, fc, r, lrs=None):
    lrs = np.array(lrs if lrs is not None else [0.0] * len(r["total"]))
    for lr in sorted(set(lrs.tolist())):
        i = lrs == lr
        pts.append((label, mk, fc, np.mean(np.array(r["total"])[i]), np.mean(np.array(r["tail_loss"])[i]),
                    np.mean(np.array(r["tail_rep"])[i]), lr))
d = json.load(open(R / "dyn.json")); ro = json.load(open(R / "rotate.json"))
sg = json.load(open(R / "sign.json")); pw = json.load(open(R / "power.json"))
add("AdamW", "o", "black", d["adamw"]); add("AdamW rotated", "o", "white", ro["adamw"], ro["adamw"]["lrs"])
add("sign-momentum", "^", "black", sg["plain"], sg["plain"]["lrs"]); add("sign-mom. rotated", "^", "white", sg["rotated"], sg["rotated"]["lrs"])
add("Muon", "s", "black", d["muon"])
for p, mk in [("0.0", "s"), ("0.5", "D"), ("1.0", "v")]:
    add(f"U S^p V^T, p={p}" + (" (=Muon, exact polar)" if p == "0.0" else " (=mom. SGD)" if p == "1.0" else ""),
        mk, "0.6", pw[p], pw[p]["lrs"])
fig, ax = plt.subplots(figsize=(7, 4.5)); seen = set()
for lab, mk, fc, tot, tail, rep, lr in pts:
    if tot > 6e-5:      # drop badly under-trained points (e.g. sign lr=3e-5)
        continue
    ax.scatter(tot, tail, marker=mk, facecolor=fc, edgecolor="black", s=45, label=None if lab in seen else lab)
    seen.add(lab)
ax.set_xlabel("total loss (all features)"); ax.set_ylabel("rare-feature loss (bottom 50%)")
ax.set_title("Frontier: lower-left is better; each point = one optimizer x LR (5 seeds)", fontsize=9)
ax.legend(fontsize=7); fig.tight_layout(); F.mkdir(exist_ok=True); fig.savefig(F / "mech_frontier.png", dpi=150)
print("| optimizer | LR | total loss | rare loss | rare kept |\n|---|---|---|---|---|")
for lab, mk, fc, tot, tail, rep, lr in sorted(pts, key=lambda p: p[3]):
    print(f"| {lab} | {lr:g} | {tot:.3e} | {tail:.3e} | {rep:.1f} |")
