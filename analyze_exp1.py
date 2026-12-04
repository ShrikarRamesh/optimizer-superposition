"""Analyze Exp 1: best LR per (opt, S, seed), matched-loss comparison, B/W figure + table."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import out_path, fig_path, load_json, RESULTS

METRICS = ["n_represented", "frac_in_superposition", "mean_interference", "dims_per_feature", "eff_rank"]


def per_seed_best(run):
    final = np.array(run["traj"][-1]["loss"]); seeds = np.array(run["seeds"])
    return {s: int(np.where(seeds == s)[0][np.argmin(final[seeds == s])]) for s in sorted(set(seeds))}


def at_matched_loss(run, k, target):
    for rec in run["traj"]:
        if rec["loss"][k] <= target:
            return {m: rec[m][k] for m in METRICS + ["loss"]} | {"step": rec["step"]}
    rec = run["traj"][-1]
    return {m: rec[m][k] for m in METRICS + ["loss"]} | {"step": rec["step"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    runs = load_json(out_path("exp1_classic.json", args.quick))
    by = {(r["opt"], r["S"]): r for r in runs}
    Ss = sorted({r["S"] for r in runs})
    rows = []
    for S in Ss:
        A, M = by[("adamw", S)], by[("muon", S)]
        bA, bM = per_seed_best(A), per_seed_best(M)
        for s in bA:
            kA, kM = bA[s], bM[s]
            target = max(A["traj"][-1]["loss"][kA], M["traj"][-1]["loss"][kM]) * 1.001
            rows.append({"S": S, "adamw": at_matched_loss(A, kA, target), "muon": at_matched_loss(M, kM, target)})

    lines = ["| S | metric | AdamW (mean ± sd) | Muon (mean ± sd) | seeds Muon>AdamW |", "|---|---|---|---|---|"]
    for S in Ss:
        rs = [r for r in rows if r["S"] == S]
        for m in ["loss"] + METRICS:
            a = np.array([r["adamw"][m] for r in rs]); u = np.array([r["muon"][m] for r in rs])
            lines.append(f"| {S} | {m} | {a.mean():.4g} ± {a.std():.2g} | {u.mean():.4g} ± {u.std():.2g} | "
                         f"{int((u > a + 1e-9).sum())}/{len(rs)} |")
    table = out_path("exp1_table.md", args.quick).with_suffix(".md")
    table.write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, m in zip(axes, ["n_represented", "frac_in_superposition", "mean_interference", "eff_rank"]):
        for opt, st in [("adamw", dict(color="black", marker="o", ls="-")),
                        ("muon", dict(color="0.5", marker="s", ls="--"))]:
            vals = np.array([[r[opt][m] for r in rows if r["S"] == S] for S in Ss])
            ax.errorbar(np.arange(len(Ss)), vals.mean(1), yerr=vals.std(1), label=opt, capsize=3, **st)
        ax.set_xticks(np.arange(len(Ss))); ax.set_xticklabels([str(s) for s in Ss], fontsize=8)
        ax.set_xlabel("feature sparsity S"); ax.set_title(m, fontsize=10)
    axes[0].legend()
    fig.suptitle("Exp 1: AdamW vs Muon at matched loss (best LR, 3 seeds)", fontsize=11)
    fig.tight_layout(); fig.savefig(fig_path("exp1_metrics_vs_sparsity.png", args.quick), dpi=150)


if __name__ == "__main__":
    main()
