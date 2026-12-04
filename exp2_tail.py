"""
Exp 2 — power-law feature frequency, AdamW vs Muon at three compute budgets.
Exp 2b (--control) — same, but both optimizers train the bias with the SAME fixed Adam LR (swept).

  python exp2_tail.py              -> results/exp2_tail.json
  python exp2_tail.py --control    -> results/exp2b_control_bias.json
"""
import argparse, time
import numpy as np
import torch
from common import get_device, make_gen, add_common_args, out_path, already_done, save_json, banner
from toy_superposition import train, sample_batch, per_feature_loss

N, M = 40, 10
SEEDS = [0, 1, 2]
GRIDS = {"adamw": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], "muon": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]}


def zero_prob(alpha, n=N, p0=0.25):
    p = p0 * (torch.arange(n, dtype=torch.float32) + 1) ** (-alpha)
    return 1 - p


def head_tail(n):
    return slice(0, n // 4), slice(n // 2, n)  # head = top 25% frequent, tail = bottom 50%


def eval_best(run, S, n, device, eval_size=100000):
    """Per seed: pick best LR by total final loss; return per-feature loss + representation."""
    W, b = run["_W"], run["_b"]
    x = sample_batch(eval_size, n, S.to(device), make_gen(device, 999), device)
    fl = per_feature_loss(W, b, x).cpu()
    rep = (W.norm(dim=1) > 0.5).float().cpu()
    final = np.array(run["traj"][-1]["loss"]); seeds = np.array(run["seeds"])
    H, T = head_tail(n)
    rows = []
    for s in sorted(set(seeds.tolist())):
        idx = np.where(seeds == s)[0]; k = int(idx[np.argmin(final[idx])])
        rows.append({"seed": int(s), "lr": run["lrs"][k], "loss": float(final[k]),
                     "head_loss": float(fl[k, H].mean()), "tail_loss": float(fl[k, T].mean()),
                     "head_rep": float(rep[k, H].sum()), "tail_rep": float(rep[k, T].sum()),
                     "feat_loss": fl[k].tolist(), "rep_by_feature": rep[k].tolist()})
    return rows


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--control", action="store_true")
    args = ap.parse_args()
    device = get_device(args.device)
    path = out_path("exp2b_control_bias.json" if args.control else "exp2_tail.json", args.quick)
    if already_done(path, args.force):
        return
    banner("Exp 2b: matched bias LR control" if args.control else "Exp 2: power-law tail", device)

    if args.control:
        alphas, budgets, bias_lrs = [1.5], [3000, 10000], [1e-3, 3e-3, 1e-2]
    else:
        alphas, budgets, bias_lrs = [0.0, 1.0, 1.5], [1000, 3000, 10000], [None]
    seeds = SEEDS
    if args.quick:
        alphas, budgets, bias_lrs, seeds = alphas[-1:], [200], bias_lrs[:1], [0]

    out = []
    for a in alphas:
        S = zero_prob(a)
        for blr in bias_lrs:
            for T in budgets:
                for opt in ["adamw", "muon"]:
                    t0 = time.time()
                    r = train(opt, S, GRIDS[opt], seeds, n=N, m=M, steps=T, warmup=min(200, T // 10),
                              log_every=T, imp=torch.ones(N), data_seed=7, bias_lr=blr,
                              device=device, keep_weights=False)
                    for row in eval_best(r, S, N, device):
                        out.append({"alpha": a, "T": T, "opt": opt, "bias_lr": blr, **row})
                    print(f"alpha={a} bias_lr={blr} T={T:<6} {opt:<6} ({time.time()-t0:.1f}s)", flush=True)
    save_json(out, path)
    summarize(out, control=args.control)
    print(f"saved {path}")


def summarize(out, control=False):
    keys = sorted({(r["alpha"], r["bias_lr"] if r["bias_lr"] is not None else -1, r["T"]) for r in out})
    print("\n| alpha | bias_lr | T | AdamW head | Muon head | AdamW tail | Muon tail | seeds Muon tail worse | seeds Muon head better | tail rep A/M |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a, blr, T in keys:
        sel = lambda o: sorted([r for r in out if r["alpha"] == a and r["T"] == T and r["opt"] == o
                                and (r["bias_lr"] if r["bias_lr"] is not None else -1) == blr],
                               key=lambda r: r["seed"])
        A, U = sel("adamw"), sel("muon")
        f = lambda L, k: np.mean([r[k] for r in L])
        tw = sum(u["tail_loss"] > x["tail_loss"] for x, u in zip(A, U))
        hb = sum(u["head_loss"] < x["head_loss"] for x, u in zip(A, U))
        print(f"| {a} | {blr if blr != -1 else 'default'} | {T} | {f(A,'head_loss'):.3g} | {f(U,'head_loss'):.3g} | "
              f"{f(A,'tail_loss'):.3g} | {f(U,'tail_loss'):.3g} | {tw}/{len(A)} | {hb}/{len(A)} | "
              f"{f(A,'tail_rep'):.2f}/{f(U,'tail_rep'):.2f} |")


if __name__ == "__main__":
    main()
