"""
Exp 4 — robustness sweep of the Exp 2 effect (this is what the GPU is for).

10 seeds; n in {40,100,200}; m in {10,20}; alpha in {1.0,1.25,1.5,2.0}; T=10k; matched bias LR.
Best LR chosen two ways (by total loss AND by tail loss) to rule out LR-selection bias.
Each config saves its own file in results/exp4[...]/ and is skipped if present -> safe to
stop and resume any time (e.g. after the college machine reboots).

  python exp4_robustness.py                       -> results/exp4/
  python exp4_robustness.py --muon-momentum 0.9   -> results/exp4_mom0.9/
  python summarize_exp4.py                        -> table + B/W figure
"""
import argparse, itertools, time
import numpy as np
import torch
from common import get_device, make_gen, add_common_args, already_done, save_json, banner, RESULTS
from toy_superposition import train, sample_batch, per_feature_loss
from exp2_tail import zero_prob, head_tail

GRIDS = {"adamw": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], "muon": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]}


def run_config(n, m, alpha, seeds, T, device, momentum, eval_size=50000, data_seed=7):
    S = zero_prob(alpha, n=n)
    x_eval = sample_batch(eval_size, n, S.to(device), make_gen(device, 999), device)
    H, Tl = head_tail(n)
    res = {"n": n, "m": m, "alpha": alpha, "T": T, "muon_momentum": momentum, "seeds": seeds}
    for opt in ["adamw", "muon"]:
        r = train(opt, S, GRIDS[opt], seeds, n=n, m=m, steps=T, warmup=200, log_every=T,
                  imp=torch.ones(n), data_seed=data_seed, bias_lr=3e-3, device=device,
                  keep_weights=False, muon_momentum=momentum)
        fl = per_feature_loss(r["_W"], r["_b"], x_eval).cpu().numpy()
        rep = (r["_W"].norm(dim=1) > 0.5).float().cpu().numpy()
        total = fl.mean(1); tail = fl[:, Tl].mean(1); sv = np.array(r["seeds"])
        per = {}
        for crit, score in [("by_total", total), ("by_tail", tail)]:
            rows = []
            for s in seeds:
                ix = np.where(sv == s)[0]; k = int(ix[np.argmin(score[ix])])
                rows.append({"seed": s, "lr": r["lrs"][k], "total": float(total[k]),
                             "head_loss": float(fl[k, H].mean()), "tail_loss": float(fl[k, Tl].mean()),
                             "tail_rep": float(rep[k, Tl].sum()), "feat_loss": fl[k].tolist()})
            per[crit] = rows
        res[opt] = per
    return res


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--steps", type=int, default=10000)
    args = ap.parse_args()
    device = get_device(args.device)
    tag = "exp4" if args.muon_momentum == 0.95 else f"exp4_mom{args.muon_momentum}"
    outdir = RESULTS / (f"quick_{tag}" if args.quick else tag); outdir.mkdir(parents=True, exist_ok=True)
    banner(f"Exp 4: robustness sweep ({tag})", device)

    ns, ms, alphas, seeds, T = [40, 100, 200], [10, 20], [1.0, 1.25, 1.5, 2.0], list(range(10)), args.steps
    if args.quick:
        ns, ms, alphas, seeds, T = [40], [10], [1.5], [0, 1], 200
    configs = [(n, m, a) for n, m, a in itertools.product(ns, ms, alphas) if m < n]
    for i, (n, m, a) in enumerate(configs, 1):
        path = outdir / f"n{n}_m{m}_a{a}.json"
        if already_done(path, args.force):
            continue
        t0 = time.time()
        save_json(run_config(n, m, a, seeds, T, device, args.muon_momentum), path)
        print(f"[{i}/{len(configs)}] n={n} m={m} alpha={a} done in {time.time()-t0:.1f}s", flush=True)
    print(f"all configs in {outdir}")


if __name__ == "__main__":
    main()
