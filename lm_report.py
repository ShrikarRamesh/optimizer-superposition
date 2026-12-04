"""Report for the transformer phase: per-bucket loss ratios Muon/AdamW vs width, + pre-registered verdict."""
import json
from pathlib import Path
import numpy as np


def report(runs_dir):
    runs_dir = Path(runs_dir)
    rs = [json.load(open(p)) for p in sorted(runs_dir.glob("main_*/result.json"))]
    sw = [json.load(open(p)) for p in sorted(runs_dir.glob("sweep_*/result.json"))]
    lines = ["## LR sweep (width 256, short runs)", "| opt | lr | val loss | head | mid | tail |", "|---|---|---|---|---|---|"]
    for r in sorted(sw, key=lambda r: (r["opt"], r["lr_adam"] if r["opt"] == "adamw" else r["lr_muon"])):
        lr = r["lr_adam"] if r["opt"] == "adamw" else r["lr_muon"]
        lines.append(f"| {r['opt']} | {lr} | {r['loss']:.4f} | {r['head']:.3f} | {r['mid']:.3f} | {r['tail']:.3f} |")
    lines += ["", "## Main runs", "| width | seed | opt | val loss | head | mid | tail |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rs, key=lambda r: (r["d"], r["seed"], r["opt"])):
        lines.append(f"| {r['d']} | {r['seed']} | {r['opt']} | {r['loss']:.4f} | {r['head']:.3f} | {r['mid']:.3f} | {r['tail']:.3f} |")
    pairs = {}
    for r in rs:
        pairs.setdefault((r["d"], r["seed"]), {})[r["opt"]] = r
    rows = []
    lines += ["", "## Muon / AdamW loss ratio per bucket (< 1 = Muon better)",
              "| width | seed | head | mid | tail | tail penalty (tail - head) |", "|---|---|---|---|---|---|"]
    for (d, s), p in sorted(pairs.items()):
        if "adamw" in p and "muon" in p:
            rt = {b: p["muon"][b] / p["adamw"][b] for b in ["head", "mid", "tail"]}
            rows.append((d, s, rt))
            lines.append(f"| {d} | {s} | {rt['head']:.4f} | {rt['mid']:.4f} | {rt['tail']:.4f} | {rt['tail']-rt['head']:+.4f} |")
    if rows:
        widths = sorted({d for d, _, _ in rows})
        pen = {d: np.mean([rt["tail"] - rt["head"] for dd, _, rt in rows if dd == d]) for d in widths}
        tail_r = {d: np.mean([rt["tail"] for dd, _, rt in rows if dd == d]) for d in widths}
        h1a = pen[widths[0]] > 0
        h1b = all(pen[widths[i]] > pen[widths[i + 1]] for i in range(len(widths) - 1))
        h2 = all(tail_r[d] <= 1 for d in widths)
        lines += ["", "## Pre-registered verdicts",
                  f"H-LM1a (tail penalty > 0 at smallest width {widths[0]}): {'PASS' if h1a else 'FAIL'} ({pen[widths[0]]:+.4f})",
                  f"H-LM1b (tail penalty decreases as width grows): {'PASS' if h1b else 'FAIL'} "
                  f"({', '.join(f'{d}: {pen[d]:+.4f}' for d in widths)})",
                  f"H-LM2 (Muon tail loss <= AdamW at every width): {'PASS' if h2 else 'FAIL'} "
                  f"({', '.join(f'{d}: {tail_r[d]:.4f}' for d in widths)})",
                  f"[{len(rows)} width-seed pairs; seeds per width: "
                  f"{ {d: sum(1 for dd, _, _ in rows if dd == d) for d in widths} }]"]
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            figs = runs_dir.parent.parent / "figures"; figs.mkdir(exist_ok=True)
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
            for b, ls in [("head", "-"), ("mid", "--"), ("tail", ":")]:
                ax[0].plot(widths, [np.mean([rt[b] for dd, _, rt in rows if dd == d]) for d in widths],
                           color="black", ls=ls, marker="o", label=b)
            ax[0].axhline(1, color="0.5", lw=.8); ax[0].set_xscale("log", base=2)
            ax[0].set_xlabel("model width d"); ax[0].set_ylabel("Muon / AdamW val loss"); ax[0].legend()
            ax[0].set_title("Per-frequency-bucket loss ratio")
            for (d, s), p in sorted(pairs.items()):
                if "adamw" in p and "muon" in p and s == 0:
                    e = np.array(p["adamw"]["bin_edges"]); c = np.sqrt(e[:-1] * e[1:])
                    ra = np.array(p["muon"]["bin_loss"]) / np.maximum(np.array(p["adamw"]["bin_loss"]), 1e-9)
                    ok = np.array(p["adamw"]["bin_tokens"]) > 200
                    ax[1].plot(c[ok], ra[ok], marker="o", ms=3, color="black",
                               ls={widths[0]: ":", widths[-1]: "-"}.get(d, "--"), label=f"d={d}")
            ax[1].axhline(1, color="0.5", lw=.8); ax[1].set_xscale("log")
            ax[1].set_xlabel("token frequency in train shard (count)"); ax[1].set_ylabel("Muon / AdamW loss")
            ax[1].set_title("By token frequency (seed 0)"); ax[1].legend(fontsize=8)
            fig.tight_layout(); fig.savefig(figs / "lm_bucket_ratios.png", dpi=150)
            lines.append(f"\nfigure: {figs / 'lm_bucket_ratios.png'}")
        except Exception as e:  # never let plotting break the report
            lines.append(f"(figure failed: {e})")
    text = "\n".join(lines); print(text)
    (runs_dir / "REPORT.md").write_text(text + "\n", encoding="utf-8")
