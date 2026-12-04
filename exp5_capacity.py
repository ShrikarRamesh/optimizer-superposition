"""
Exp 5 — CONFIRMATORY: does Muon lose rare features exactly where they compete for capacity?
Pre-registered in HYPOTHESES.md before running. Fresh seeds (100-109) and data stream (data_seed=8).
Sweeps capacity m at n=200 so rare features go floor -> contested -> saturated.

  python exp5_capacity.py          -> results/exp5/  (resumable, one file per config)
  python exp5_capacity.py --verdict   (prints the pre-registered verdict + figure from what exists)
"""
import argparse, glob, json, time
import numpy as np
from common import get_device, add_common_args, already_done, save_json, banner, RESULTS, FIGS
from exp4_robustness import run_config

N, MS, ALPHAS, SEEDS, T = 200, [6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64], [1.0, 1.5], list(range(100, 110)), 10000


def verdict(outdir, figpath):
    res = [json.load(open(p)) for p in sorted(glob.glob(str(outdir / "*.json")))]
    if not res:
        raise SystemExit(f"no results in {outdir}")
    lines = ["| alpha | m | q (pooled) | regime | Muon fewer rare feats (by total) | (by tail) | mean diff % tail | tail loss ratio M/A |",
             "|---|---|---|---|---|---|---|---|"]
    h5a, h5b, h5c, curves = [], [], [], {}
    for r in sorted(res, key=lambda r: (r["alpha"], r["m"])):
        nt = r["n"] - r["n"] // 2
        A, U = r["adamw"]["by_total"], r["muon"]["by_total"]
        q = (np.mean([a["tail_rep"] for a in A]) + np.mean([u["tail_rep"] for u in U])) / (2 * nt)
        cnt = {c: sum(u["tail_rep"] < a["tail_rep"] for a, u in zip(r["adamw"][c], r["muon"][c])) for c in ["by_total", "by_tail"]}
        diff = np.array([u["tail_rep"] - a["tail_rep"] for a, u in zip(A, U)]) / nt * 100
        ratio = np.mean([u["tail_loss"] / a["tail_loss"] for a, u in zip(A, U)])
        regime = "contested" if 0.15 <= q <= 0.85 else ("outside" if (q > 0.95 or q < 0.05) else "between")
        if regime == "contested":
            h5a.append(min(cnt.values()) >= 8); h5c.append(ratio > 1)
        if regime == "outside":
            h5b.append(abs(diff.mean()) < 3)
        curves.setdefault(r["alpha"], []).append((r["m"], q, diff.mean(), diff.std()))
        lines.append(f"| {r['alpha']} | {r['m']} | {q:.2f} | {regime} | {cnt['by_total']}/{len(A)} | {cnt['by_tail']}/{len(A)} | "
                     f"{diff.mean():+.1f} | {ratio:.3f} |")
    ok = lambda L: ("PASS" if L and all(L) else "FAIL" if L else "n/a (no configs)") + f" ({sum(L)}/{len(L)})"
    lines += ["", f"H5a (effect in every contested config): {ok(h5a)}",
              f"H5b (no effect outside): {ok(h5b)}", f"H5c (tail loss ratio > 1 when contested): {ok(h5c)}",
              f"VERDICT: {'H5 CONFIRMED' if h5a and all(h5a) and h5b and all(h5b) else 'H5 NOT CONFIRMED'}"
              f"{'' if len(res) == len(MS) * len(ALPHAS) else f'  [only {len(res)}/{len(MS)*len(ALPHAS)} configs finished]'}"]
    text = "\n".join(lines); print(text); (outdir / "VERDICT.md").write_text(text + "\n", encoding="utf-8")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for (a, c), ls in zip(sorted(curves.items()), ["-", "--"]):
        c = sorted(c); ms = [x[0] for x in c]
        ax[0].plot(ms, [x[1] for x in c], color="black", ls=ls, marker="o", ms=3, label=f"alpha={a}")
        ax[1].errorbar(ms, [x[2] for x in c], yerr=[x[3] for x in c], color="black", ls=ls, marker="o", ms=3,
                       capsize=2, label=f"alpha={a}")
    ax[0].axhspan(0.15, 0.85, color="0.92", zorder=0); ax[0].set_ylabel("q: pooled fraction of rare features represented")
    ax[1].axhline(0, color="black", lw=.8); ax[1].set_ylabel("Muon - AdamW rare features (% of tail)")
    for a_ in ax:
        a_.set_xscale("log"); a_.set_xlabel("hidden dims m (n=200 features)"); a_.legend(fontsize=8)
    fig.suptitle("Exp 5 (confirmatory): capacity sweep, fresh seeds", fontsize=11)
    fig.tight_layout(); FIGS.mkdir(exist_ok=True); fig.savefig(figpath, dpi=150); print("wrote", figpath)


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--verdict", action="store_true")
    args = ap.parse_args()
    outdir = RESULTS / ("quick_exp5" if args.quick else "exp5"); outdir.mkdir(parents=True, exist_ok=True)
    figpath = FIGS / ("quick_exp5_capacity.png" if args.quick else "exp5_capacity.png")
    if args.verdict:
        return verdict(outdir, figpath)
    device = get_device(args.device)
    banner("Exp 5: confirmatory capacity sweep", device)
    ms, alphas, seeds, steps = MS, ALPHAS, SEEDS, T
    if args.quick:
        ms, alphas, seeds, steps = [8, 32], [1.5], [100, 101], 200
    cfgs = [(a, m) for a in alphas for m in ms]
    for i, (a, m) in enumerate(cfgs, 1):
        path = outdir / f"n{N}_m{m}_a{a}.json"
        if already_done(path, args.force):
            continue
        t0 = time.time()
        save_json(run_config(N, m, a, seeds, steps, device, 0.95, data_seed=8), path)
        print(f"[{i}/{len(cfgs)}] alpha={a} m={m} done in {time.time()-t0:.1f}s", flush=True)
    verdict(outdir, figpath)


if __name__ == "__main__":
    main()
