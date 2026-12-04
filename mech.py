"""
Mechanism experiments (contested regime: n=200, m=20, alpha=1.5, uniform importance, matched bias LR).
Fresh seeds (200-204) and data stream (data_seed=9).

  M1 dynamics : AdamW vs Muon, per-feature norms logged through training
                -> are rare features never learned, or learned then dropped?
  M2 switch   : swap optimizer at 30% or 70% of training (AdamW->Muon, Muon->AdamW)
                -> early basin commitment vs late-stage refinement?
  M2b early   : same, switching at 2%, 5%, 10% (feature sets lock in by ~10-22%)
  M4 rotate   : features rotated away from parameter coordinates (W = V R^T); Adam is not rotation-invariant
  M5 sign     : sign-momentum (element-wise normalization only), plain and rotated
  M3 power    : update = U S^p V^T (Frobenius-matched to Muon), p in {0,.25,.5,.75,1}
                p=0 is exact Muon (polar factor), p=1 is normalized momentum SGD
                -> is spectral FLATTENING itself what costs rare features (dose-response)?

  python mech.py dyn | switch | power   [--device cuda] [--quick]
  python mech.py report                  -> tables + figures/mech_*.png
"""
import argparse, json, math, sys, time
import numpy as np
import torch
from common import get_device, make_gen, save_json, banner, RESULTS, FIGS
from toy_superposition import (BatchedAdamW, BatchedMuon, sample_batch, loss_per_model,
                               per_feature_loss, lr_schedule)
from exp2_tail import zero_prob

N, M, ALPHA = 200, 20, 1.5
SEEDS = [200, 201, 202, 203, 204]
STEPS = 10000
BEST_LR = {"adamw": 1e-3, "muon": 1e-2}   # best LRs for this config in Exp 4 (by total loss)
BIAS_LR = 3e-3
OUT = RESULTS / "mech"


class BatchedSpectralPower:
    """Momentum (Nesterov) -> U S^p V^T, rescaled to the Frobenius norm of the polar factor."""
    def __init__(self, p_, lr, power, momentum=0.95):
        self.p, self.lr, self.power, self.mu = p_, lr, power, momentum
        self.buf = torch.zeros_like(p_)

    @torch.no_grad()
    def step(self, grad, lr_mult):
        self.buf.mul_(self.mu).add_(grad)
        g = grad + self.mu * self.buf
        U, S, Vh = torch.linalg.svd(g, full_matrices=False)
        Sp = S.clamp(min=1e-12) ** self.power
        Sp = Sp * (S.shape[-1] ** 0.5) / (Sp.norm(dim=-1, keepdim=True) + 1e-12)  # same ||.||_F as UV^T
        O = U @ torch.diag_embed(Sp) @ Vh
        self.p.sub_((self.lr * lr_mult).view(-1, 1, 1) * O)


class BatchedSignMomentum:
    """signSGD with (EMA) momentum: element-wise magnitude normalization, no second-moment statistics."""
    def __init__(self, p_, lr, beta=0.9):
        self.p, self.lr, self.beta = p_, lr, beta
        self.buf = torch.zeros_like(p_)

    @torch.no_grad()
    def step(self, grad, lr_mult):
        self.buf.mul_(self.beta).add_(grad, alpha=1 - self.beta)
        self.p.sub_((self.lr * lr_mult).view(-1, 1, 1) * torch.sign(self.buf))


def make_opt(kind, W, b, lr_vec, power=None):
    if kind == "adamw":
        optW = BatchedAdamW(W.data, lr_vec)
    elif kind == "muon":
        optW = BatchedMuon(W.data, lr_vec)
    elif kind == "sign":
        optW = BatchedSignMomentum(W.data, lr_vec)
    elif kind == "power":
        optW = BatchedSpectralPower(W.data, lr_vec, power)
    else:
        raise ValueError(kind)
    return optW, BatchedAdamW(b.data, torch.full_like(lr_vec, BIAS_LR))


def rotation(seed, device):
    g = torch.Generator().manual_seed(7000 + seed)
    Q, R_ = torch.linalg.qr(torch.randn(N, N, generator=g))
    return (Q * torch.sign(torch.diagonal(R_))).to(device)          # Haar-random orthogonal


def run(phases, seeds, lrs_per_phase, device, steps=STEPS, log_every=250, power=None, rotate=False):
    """phases: list of (optimizer_kind, start_fraction). Fresh optimizer state at each switch;
    the cosine LR schedule continues on the global step. lrs_per_phase: list of per-model LR lists."""
    K = len(lrs_per_phase[0])
    seed_vec = [seeds[k % len(seeds)] for k in range(K)]
    S = zero_prob(ALPHA, n=N).to(device)
    W = torch.empty(K, M, N)
    for k, s in enumerate(seed_vec):
        g = torch.Generator().manual_seed(1000 + s)
        W[k] = torch.randn(M, N, generator=g) * (2 / (M + N)) ** 0.5
    W = W.to(device).requires_grad_(True)
    b = torch.zeros(K, N, device=device).requires_grad_(True)
    imp = torch.ones(N, device=device)
    gen = make_gen(device, 9)
    Rt = torch.stack([rotation(s_, device).T for s_ in seed_vec]) if rotate else None   # (K, N, N)
    weff = (lambda V: torch.bmm(V, Rt)) if rotate else (lambda V: V)
    if rotate:  # start from the SAME effective weights as the unrotated run: V0 = W0 R
        with torch.no_grad():
            W.copy_(torch.bmm(W, Rt.transpose(1, 2)))
    x_eval = sample_batch(50000, N, S, make_gen(device, 999), device)
    starts = [int(f * steps) for _, f in phases]
    norms_log, steps_log, cur = [], [], -1
    for t in range(steps + 1):
        ph = max(i for i, st in enumerate(starts) if st <= t)
        if ph != cur:
            cur = ph
            lr_vec = torch.tensor(lrs_per_phase[ph], dtype=torch.float32, device=device)
            optW, optb = make_opt(phases[ph][0], W, b, lr_vec, power)
        if t % log_every == 0 or t == steps:
            norms_log.append(weff(W.detach()).norm(dim=1).cpu().tolist()); steps_log.append(t)
        if t == steps:
            break
        x = sample_batch(1024, N, S, gen, device)
        L = loss_per_model(weff(W), b, x, imp).sum()
        gW, gb = torch.autograd.grad(L, [W, b])
        lm = lr_schedule(t, steps, 200)
        optW.step(gW, lm); optb.step(gb, lm)
    fl = per_feature_loss(weff(W.detach()), b.detach(), x_eval).cpu().numpy()
    return {"seeds": seed_vec, "steps": steps_log, "norms": norms_log,
            "feat_loss": fl.tolist(), "total": fl.mean(1).tolist(),
            "tail_loss": fl[:, N // 2:].mean(1).tolist(),
            "tail_rep": (np.array(norms_log[-1])[:, N // 2:] > 0.5).sum(1).tolist(),
            "head_loss": fl[:, :N // 4].mean(1).tolist()}


def exp_dyn(device, seeds, steps):
    out = {}
    for opt in ["adamw", "muon"]:
        t0 = time.time()
        out[opt] = run([(opt, 0.0)], seeds, [[BEST_LR[opt]] * len(seeds)], device, steps)
        print(f"dyn {opt}: tail_rep {out[opt]['tail_rep']} ({time.time()-t0:.0f}s)", flush=True)
    return out


def exp_switch(device, seeds, steps):
    out = {}
    for name, a, bopt, f in [("adamw->muon@0.3", "adamw", "muon", 0.3), ("muon->adamw@0.3", "muon", "adamw", 0.3),
                             ("adamw->muon@0.7", "adamw", "muon", 0.7), ("muon->adamw@0.7", "muon", "adamw", 0.7)]:
        t0 = time.time()
        out[name] = run([(a, 0.0), (bopt, f)], seeds,
                        [[BEST_LR[a]] * len(seeds), [BEST_LR[bopt]] * len(seeds)], device, steps)
        print(f"switch {name}: tail_rep {out[name]['tail_rep']} ({time.time()-t0:.0f}s)", flush=True)
    return out


def exp_early(device, seeds, steps):
    """Feature sets lock in by ~10-22% of training, so switch earlier: 2%, 5%, 10%."""
    out = {}
    for f in [0.02, 0.05, 0.1]:
        for a, bopt in [("adamw", "muon"), ("muon", "adamw")]:
            name = f"{a}->{bopt}@{f}"; t0 = time.time()
            out[name] = run([(a, 0.0), (bopt, f)], seeds,
                            [[BEST_LR[a]] * len(seeds), [BEST_LR[bopt]] * len(seeds)], device, steps)
            out[name].pop("norms")
            print(f"early {name}: tail_rep {out[name]['tail_rep']} ({time.time()-t0:.0f}s)", flush=True)
    return out


def exp_rotate(device, seeds, steps):
    """Optimize V with W = V R^T (R random orthogonal): same function class and same initial W, but features are
    no longer aligned with parameter coordinates. Muon/SGD are invariant to this; Adam is not."""
    out = {}
    for opt, grid in [("adamw", [3e-4, 1e-3, 3e-3]), ("muon", [1e-2])]:
        t0 = time.time()
        lrs = [lr for lr in grid for _ in seeds]
        r = run([(opt, 0.0)], seeds, [lrs], device, steps, rotate=True)
        r["lrs"] = lrs; r.pop("norms")
        out[opt] = r
        print(f"rotate {opt}: tail_rep {r['tail_rep']} ({time.time()-t0:.0f}s)", flush=True)
    return out


def exp_sign(device, seeds, steps):
    """Is element-wise normalization the protective ingredient? sign-momentum, unrotated and rotated."""
    out, grid = {}, [3e-4, 1e-3, 3e-3]
    for rot in [False, True]:
        t0 = time.time()
        lrs = [lr for lr in grid for _ in seeds]
        r = run([("sign", 0.0)], seeds, [lrs], device, steps, rotate=rot)
        r["lrs"] = lrs; r.pop("norms")
        out["rotated" if rot else "plain"] = r
        print(f"sign rotate={rot}: tail_rep {r['tail_rep']} ({time.time()-t0:.0f}s)", flush=True)
    return out


def exp_power(device, seeds, steps):
    grid = [3e-3, 1e-2, 3e-2]
    out = {}
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        t0 = time.time()
        lrs = [lr for lr in grid for _ in seeds]
        r = run([("power", 0.0)], seeds, [lrs], device, steps, power=p)
        r["lrs"] = lrs
        r.pop("norms"); r["steps"] = []
        out[str(p)] = r
        print(f"power p={p}: ({time.time()-t0:.0f}s)", flush=True)
    return out


def best_by_seed(r, key="total"):
    """indices of best LR per seed (for power runs)."""
    seeds = np.array(r["seeds"]); score = np.array(r[key])
    return [int(np.where(seeds == s)[0][np.argmin(score[seeds == s])]) for s in sorted(set(seeds.tolist()))]


def report(quick):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    tag = "quick_" if quick else ""
    lines = []
    d = json.load(open(OUT / f"{tag}dyn.json"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for opt, ls in [("adamw", "-"), ("muon", "--")]:
        nm = np.array(d[opt]["norms"])              # (T, K, N)
        st = d[opt]["steps"]
        rep_tail = (nm[:, :, N // 2:] > 0.5).sum(2)  # (T, K)
        rep_mid = (nm[:, :, N // 4:N // 2] > 0.5).sum(2)
        ax[0].plot(st, rep_tail.mean(1), color="black", ls=ls, label=f"{opt}: rare (bottom 50%)")
        ax[0].plot(st, rep_mid.mean(1), color="0.55", ls=ls, label=f"{opt}: mid (25-50%)")
        ax[1].plot(st, nm[:, :, N // 2:].mean((1, 2)), color="black", ls=ls, label=f"{opt}: rare")
        ax[1].plot(st, nm[:, :, :N // 4].mean((1, 2)), color="0.55", ls=ls, label=f"{opt}: frequent")
        peak = rep_tail.mean(1).max(); final = rep_tail.mean(1)[-1]
        lines.append(f"dyn {opt}: rare features represented peak {peak:.1f} at step {st[int(rep_tail.mean(1).argmax())]}, "
                     f"final {final:.1f}; final tail loss {np.mean(d[opt]['tail_loss']):.3e}, total {np.mean(d[opt]['total']):.3e}")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("features represented (norm > 0.5)"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("step"); ax[1].set_ylabel("mean feature norm"); ax[1].legend(fontsize=7)
    fig.suptitle(f"M1 dynamics: n={N}, m={M}, alpha={ALPHA}", fontsize=10); fig.tight_layout()
    fig.savefig(FIGS / f"{tag}mech_dynamics.png", dpi=150)

    s = json.load(open(OUT / f"{tag}switch.json"))
    if (OUT / f"{tag}early.json").exists():
        s = {**json.load(open(OUT / f"{tag}early.json")), **s}
    lines.append("\n| run | rare feats represented (of 100) | tail loss | total loss |\n|---|---|---|---|")
    for name, r in [("adamw (pure)", d["adamw"]), ("muon (pure)", d["muon"])] + list(s.items()):
        lines.append(f"| {name} | {np.mean(r['tail_rep']):.1f} ± {np.std(r['tail_rep']):.1f} | "
                     f"{np.mean(r['tail_loss']):.3e} | {np.mean(r['total']):.3e} |")

    pw = json.load(open(OUT / f"{tag}power.json"))
    lines.append("\n| p (0=Muon, 1=momentum SGD) | rare feats represented | tail loss | total loss | best LRs |\n|---|---|---|---|---|")
    ps, reps, sds = [], [], []
    for p, r in sorted(pw.items(), key=lambda kv: float(kv[0])):
        ix = best_by_seed(r)
        tr = np.array(r["tail_rep"])[ix]
        ps.append(float(p)); reps.append(tr.mean()); sds.append(tr.std())
        lines.append(f"| {p} | {tr.mean():.1f} ± {tr.std():.1f} | {np.array(r['tail_loss'])[ix].mean():.3e} | "
                     f"{np.array(r['total'])[ix].mean():.3e} | {sorted({r['lrs'][i] for i in ix})} |")
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.errorbar(ps, reps, yerr=sds, color="black", marker="o", capsize=3)
    for opt, ls in [("adamw", ":"), ("muon", "--")]:
        ax.axhline(np.mean(d[opt]["tail_rep"]), color="0.5", ls=ls, label=f"{opt} (pure, ref.)")
    ax.set_xlabel("spectral power p  (0 = fully flattened, like Muon)"); ax.set_ylabel("rare features represented")
    ax.legend(fontsize=8); fig.suptitle("M3: dose-response of spectral flattening", fontsize=10); fig.tight_layout()
    fig.savefig(FIGS / f"{tag}mech_power.png", dpi=150)
    # ---- switch timing figure
    if (OUT / f"{tag}early.json").exists():
        allsw = {**json.load(open(OUT / f"{tag}early.json")), **json.load(open(OUT / f"{tag}switch.json"))}
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for a, bopt, ls in [("adamw", "muon", "-"), ("muon", "adamw", "--")]:
            fs = sorted(float(k.split("@")[1]) for k in allsw if k.startswith(f"{a}->"))
            ys = [np.mean(allsw[f"{a}->{bopt}@{f:g}"]["tail_rep"]) for f in fs]
            es = [np.std(allsw[f"{a}->{bopt}@{f:g}"]["tail_rep"]) for f in fs]
            ax.errorbar([100 * f for f in fs], ys, yerr=es, color="black", ls=ls, marker="o", capsize=3,
                        label=f"{a} first, then {bopt}")
        for opt, ls in [("adamw", ":"), ("muon", "-.")]:
            ax.axhline(np.mean(d[opt]["tail_rep"]), color="0.5", ls=ls, lw=1, label=f"pure {opt}")
        ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 30, 70]); ax.set_xticklabels(["2", "5", "10", "30", "70"])
        ax.minorticks_off(); ax.set_xlabel("switch point (% of training)"); ax.set_ylabel("rare features kept (of 100)")
        ax.legend(fontsize=7); fig.suptitle("M2: which optimizer runs the first few % decides", fontsize=10)
        fig.tight_layout(); fig.savefig(FIGS / f"{tag}mech_switch.png", dpi=150)
    # ---- optimizer family comparison (rotation + sign)
    fam = [("AdamW", d["adamw"]["tail_rep"]), ("Muon", d["muon"]["tail_rep"])]
    def best(r):
        ix = best_by_seed(r); return list(np.array(r["tail_rep"])[ix])
    if (OUT / f"{tag}rotate.json").exists():
        ro = json.load(open(OUT / f"{tag}rotate.json"))
        fam.insert(1, ("AdamW, rotated basis", best(ro["adamw"])))
        fam.append(("Muon, rotated (must = Muon)", ro["muon"]["tail_rep"]))
    if (OUT / f"{tag}sign.json").exists():
        sg = json.load(open(OUT / f"{tag}sign.json"))
        fam.insert(2, ("sign-momentum", best(sg["plain"]))); fam.insert(3, ("sign-momentum, rotated", best(sg["rotated"])))
    fam.append(("momentum SGD (p=1)", best(pw["1.0"])))
    lines.append("\n| optimizer | rare feats kept (best LR per seed) |\n|---|---|")
    for n_, v in fam:
        lines.append(f"| {n_} | {np.mean(v):.1f} ± {np.std(v):.1f}  {list(map(int, v))} |")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(range(len(fam)), [np.mean(v) for _, v in fam], xerr=[np.std(v) for _, v in fam], color="0.75",
            edgecolor="black", capsize=3)
    ax.set_yticks(range(len(fam))); ax.set_yticklabels([n_ for n_, _ in fam], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("rare features kept (of 100), n=200, m=20, alpha=1.5")
    fig.suptitle("Which optimizer ingredient protects rare features?", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGS / f"{tag}mech_family.png", dpi=150)
    text = "\n".join(lines); print(text); (OUT / f"{tag}REPORT.md").write_text(text + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["dyn", "switch", "early", "power", "rotate", "sign", "report", "all"])
    ap.add_argument("--device", default="auto"); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); FIGS.mkdir(exist_ok=True)
    if args.what == "report":
        return report(args.quick)
    device = get_device(args.device)
    seeds, steps = (SEEDS[:2], 300) if args.quick else (SEEDS, STEPS)
    tag = "quick_" if args.quick else ""
    todo = ["dyn", "switch", "early", "power", "rotate", "sign"] if args.what == "all" else [args.what]
    for w in todo:
        path = OUT / f"{tag}{w}.json"
        if path.exists():
            print(f"[skip] {path.name}"); continue
        banner(f"mech {w}", device)
        save_json({"dyn": exp_dyn, "switch": exp_switch, "early": exp_early, "power": exp_power, "rotate": exp_rotate, "sign": exp_sign}[w](device, seeds, steps), path)
    if args.what == "all":
        report(args.quick)


if __name__ == "__main__":
    main()
