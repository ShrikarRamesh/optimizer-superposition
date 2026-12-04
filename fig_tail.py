"""B/W figure from Exp 2b: per-feature loss vs frequency rank (alpha=1.5, T=10k, bias LR 3e-3)."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import out_path, fig_path, load_json


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rows = load_json(out_path("exp2b_control_bias.json", args.quick))
    T = max(r["T"] for r in rows)
    blr = 3e-3 if any(r["bias_lr"] == 3e-3 for r in rows) else rows[0]["bias_lr"]
    sel = {o: np.array([r["feat_loss"] for r in rows if r["opt"] == o and r["T"] == T and r["bias_lr"] == blr])
           for o in ["adamw", "muon"]}
    n = sel["adamw"].shape[1]; x = np.arange(1, n + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for opt, st in [("adamw", dict(color="black", ls="-", marker="o", ms=3)),
                    ("muon", dict(color="0.45", ls="--", marker="s", ms=3))]:
        c = sel[opt]; ax[0].plot(x, c.mean(0), label=opt, **st)
        ax[0].fill_between(x, c.min(0), c.max(0), color=st["color"], alpha=.15)
    ax[0].set_yscale("log"); ax[0].set_xlabel("feature frequency rank (1 = most frequent)")
    ax[0].set_ylabel("per-feature MSE"); ax[0].set_title("Per-feature loss (mean, min-max over seeds)"); ax[0].legend()
    ratio = sel["muon"].mean(0) / sel["adamw"].mean(0)
    ax[1].bar(x, ratio, color=["black" if v > 1 else "0.7" for v in ratio])
    ax[1].axhline(1, color="black", lw=.8); ax[1].set_xlabel("feature frequency rank")
    ax[1].set_ylabel("Muon / AdamW loss"); ax[1].set_title("> 1: Muon worse on that feature")
    fig.suptitle(f"Exp 2b: power-law frequency, T={T}, matched bias LR={blr}", fontsize=10)
    fig.tight_layout(); fig.savefig(fig_path("exp2_tail_main.png", args.quick), dpi=150)
    print(f"head ratio {ratio[:n//4].mean():.3f}  tail ratio {ratio[n//2:].mean():.3f}")


if __name__ == "__main__":
    main()
