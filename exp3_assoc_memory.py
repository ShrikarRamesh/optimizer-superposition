"""
Exp 3 — POSITIVE CONTROL: linear associative memory (the setting where Muon is reported to
learn rare items BETTER than Adam; Wang et al. 2025, "Muon Outperforms Adam in Tail-End
Associative Memory Learning").

  item i has fixed random input embedding u_i and output embedding v_i in R^d
  logits_j = v_j^T W u_i, cross-entropy with target i; W (d x d) is the only trained matrix
  item frequency p_i ∝ (i+1)^-alpha

If this harness reproduces "Muon better on the tail" HERE, while Exp 2 shows the reverse under
superposition, that contrast is the paper's hook. If it does NOT reproduce, investigate before
trusting Exp 2.

  python exp3_assoc_memory.py          -> results/exp3_assoc_memory.json
"""
import argparse, time
import numpy as np
import torch
import torch.nn.functional as F
from common import get_device, make_gen, add_common_args, out_path, already_done, save_json, banner
from toy_superposition import BatchedAdamW, BatchedMuon, lr_schedule

# Grids widened after a CPU sanity check put both best LRs at the old grid edge.
GRIDS = {"adamw": [1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0], "muon": [1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0]}


def run(opt_name, N, d, alpha, lrs, seeds, steps, batch, device, warmup=100):
    K = len(lrs) * len(seeds)
    lr_vec = torch.tensor([lr for lr in lrs for _ in seeds], dtype=torch.float32, device=device)
    seed_vec = [s for _ in lrs for s in seeds]
    U = torch.empty(K, N, d); V = torch.empty(K, N, d)
    for k, s in enumerate(seed_vec):
        g = torch.Generator().manual_seed(2000 + s)
        U[k] = torch.randn(N, d, generator=g) / d ** 0.5
        V[k] = torch.randn(N, d, generator=g) / d ** 0.5
    U, V = U.to(device), V.to(device)
    W = torch.zeros(K, d, d, device=device, requires_grad=True)
    opt = BatchedAdamW(W.data, lr_vec) if opt_name == "adamw" else BatchedMuon(W.data, lr_vec)

    p = (torch.arange(N, dtype=torch.float32) + 1) ** (-alpha)
    p = (p / p.sum()).to(device)
    gen = make_gen(device, 7)
    ar = torch.arange(K, device=device)[:, None]
    for t in range(steps):
        idx = torch.multinomial(p, batch, replacement=True, generator=gen)       # (B,)
        h = torch.einsum("kij,kbj->kbi", W, U[:, idx])                          # (K,B,d)
        logits = torch.einsum("kbi,kni->kbn", h, V)                              # (K,B,N)
        loss = F.cross_entropy(logits.reshape(-1, N), idx.repeat(K)) * K
        (gW,) = torch.autograd.grad(loss, [W])
        opt.step(gW, lr_schedule(t, steps, warmup))

    # eval: every item once -> per-item loss and accuracy
    with torch.no_grad():
        item_loss = torch.zeros(K, N, device=device); item_acc = torch.zeros(K, N, device=device)
        for i in range(0, N, 256):
            ids = torch.arange(i, min(N, i + 256), device=device)
            lg = torch.einsum("kbi,kni->kbn", torch.einsum("kij,kbj->kbi", W, U[:, ids]), V)
            item_loss[:, ids] = F.cross_entropy(lg.reshape(-1, N), ids.repeat(K), reduction="none").view(K, -1)
            item_acc[:, ids] = (lg.argmax(-1) == ids[None]).float()
        train_loss = (item_loss * p[None]).sum(1)                                # frequency-weighted
    return lr_vec.tolist(), seed_vec, train_loss.cpu().numpy(), item_loss.cpu().numpy(), item_acc.cpu().numpy()


def main():
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()
    device = get_device(args.device)
    path = out_path("exp3_assoc_memory.json", args.quick)
    if already_done(path, args.force):
        return
    banner("Exp 3: associative-memory positive control", device)

    # Learnable regime (d^2 >> N). Note: this problem is CONVEX in W, so at full convergence both
    # optimizers reach the same optimum; the optimizer can only change SPEED. Hence fixed budgets.
    configs = [(512, 64), (1024, 64)]           # (N items, d dims)
    alphas, budgets, seeds, batch = [0.0, 0.5, 1.0, 1.5], [300, 1000, 3000], [0, 1, 2], 1024
    if args.quick:
        configs, alphas, budgets, seeds, batch = [(256, 16)], [1.5], [100], [0], 256

    out = []
    for N, d in configs:
        head, tail = slice(0, N // 10), slice(N // 2, N)
        for a in alphas:
            for T in budgets:
                for opt in ["adamw", "muon"]:
                    t0 = time.time()
                    lrs, sv, tl, il, ia = run(opt, N, d, a, GRIDS[opt], seeds, T, batch, device)
                    sv = np.array(sv)
                    for s in seeds:
                        ix = np.where(sv == s)[0]; k = int(ix[np.argmin(tl[ix])])
                        out.append({"N": N, "d": d, "alpha": a, "T": T, "opt": opt, "seed": s, "lr": lrs[k],
                                    "train_loss": float(tl[k]),
                                    "head_loss": float(il[k, head].mean()), "tail_loss": float(il[k, tail].mean()),
                                    "head_acc": float(ia[k, head].mean()), "tail_acc": float(ia[k, tail].mean())})
                    print(f"N={N} d={d} alpha={a} T={T:<5} {opt:<6} ({time.time()-t0:.1f}s)", flush=True)
    save_json(out, path)

    print("\n| N | d | alpha | T | tail acc A/M | tail loss A/M | seeds Muon tail-loss better | head acc A/M |")
    print("|---|---|---|---|---|---|---|---|")
    for N, d in configs:
        for a in alphas:
            for T in budgets:
                sel = lambda o: sorted([r for r in out if (r["N"], r["d"], r["alpha"], r["T"], r["opt"]) ==
                                        (N, d, a, T, o)], key=lambda r: r["seed"])
                A, Mu = sel("adamw"), sel("muon"); f = lambda L, k: np.mean([r[k] for r in L])
                better = sum(u["tail_acc"] > x["tail_acc"] for x, u in zip(A, Mu))
                print(f"| {N} | {d} | {a} | {T} | {f(A,'tail_acc'):.3f}/{f(Mu,'tail_acc'):.3f} | {better}/{len(A)} | "
                      f"{f(A,'tail_loss'):.3g}/{f(Mu,'tail_loss'):.3g} | "
                      f"{f(A,'head_acc'):.3f}/{f(Mu,'head_acc'):.3f} |")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
