"""Summarize Exp 4: per-config sign counts + B/W figure of Muon/AdamW tail and head loss ratios."""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS, fig_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="exp4")
    args = ap.parse_args()
    d = RESULTS / (f"quick_{args.tag}" if args.quick else args.tag)
    res = [json.load(open(p)) for p in sorted(d.glob("*.json"))]
    if not res:
        raise SystemExit(f"no results in {d}")
    lines = []
    for crit in ["by_total", "by_tail"]:
        lines += [f"\n### LR selected {crit.replace('_', ' ')}",
                  "| n | m | alpha | tail ratio M/A (mean) | seeds Muon tail worse | head ratio M/A | seeds Muon head better | tail rep A/M |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sorted(res, key=lambda r: (r["n"], r["m"], r["alpha"])):
            A, U = r["adamw"][crit], r["muon"][crit]
            tr = np.array([u["tail_loss"] / a["tail_loss"] for a, u in zip(A, U)])
            hr = np.array([u["head_loss"] / a["head_loss"] for a, u in zip(A, U)])
            lines.append(f"| {r['n']} | {r['m']} | {r['alpha']} | {tr.mean():.3f} | {(tr > 1).sum()}/{len(tr)} | "
                         f"{hr.mean():.3f} | {(hr < 1).sum()}/{len(hr)} | "
                         f"{np.mean([a['tail_rep'] for a in A]):.1f}/{np.mean([u['tail_rep'] for u in U]):.1f} |")
    text = "\n".join(lines); print(text)
    (d / "SUMMARY.md").write_text(text + "\n", encoding="utf-8")

    pairs = sorted({(r["n"], r["m"]) for r in res})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    styles = ["-", "--", ":", "-.", (0, (5, 1)), (0, (1, 1))]
    for ax, key, title in [(axes[0], "tail_loss", "tail (rarest 50%)"), (axes[1], "head_loss", "head (top 25%)")]:
        for (n, m), ls in zip(pairs, styles):
            rs = sorted([r for r in res if (r["n"], r["m"]) == (n, m)], key=lambda r: r["alpha"])
            al = [r["alpha"] for r in rs]
            rat = [np.array([u[key] / a[key] for a, u in zip(r["adamw"]["by_total"], r["muon"]["by_total"])]) for r in rs]
            ax.errorbar(al, [x.mean() for x in rat], yerr=[x.std() for x in rat], color="black", ls=ls,
                        marker="o", ms=3, capsize=2, label=f"n={n}, m={m}")
        ax.axhline(1, color="0.5", lw=.8); ax.set_xlabel("power-law exponent alpha")
        ax.set_title(f"Muon / AdamW loss: {title}")
    axes[0].set_ylabel("ratio (>1 = Muon worse)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_path(f"{args.tag}_ratios.png", args.quick), dpi=150)
    print(f"wrote {d / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
