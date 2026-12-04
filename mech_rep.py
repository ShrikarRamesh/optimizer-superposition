"""
Mechanism REPLICATION — confirmatory (pre-registered in HYPOTHESES.md before running).
Repeats the exploratory mechanism results (mech.py: one config, 5 seeds) at 3 contested configs with 10 fresh
seeds (300-309) and a fresh data stream (data_seed=10), and tests the AdamW-then-Muon schedule.

Configs (contested in Exp 5):  (alpha 1.0, m 20)  (alpha 1.5, m 24)  (alpha 1.5, m 20, the original, new seeds)
Arms (LR grid x 10 seeds; best LR per seed by total loss):
  adamw, muon, sgd (= U S^1 V^T: normalized momentum SGD), sign (sign-momentum),
  adamw_rot, sign_rot (features rotated away from parameter coordinates, W = V R^T)
Schedule arms (per-seed best LRs from the pure adamw / muon runs): AdamW first, switch to Muon at 2/5/10/30%.

  python mech_rep.py run   [--device cpu|cuda] [--quick]   (resumable: one json per config x arm)
  python mech_rep.py extend [--device ...] [--quick]   (one more LR past each grid edge; run after 'run')
  python mech_rep.py report [--quick]                      -> results/mech_rep/REPORT.md + figures/mech_rep_*.png
"""
import argparse, json, time
import numpy as np
import torch
from common import get_device, make_gen, save_json, banner, RESULTS, FIGS
from toy_superposition import BatchedAdamW, BatchedMuon, sample_batch, loss_per_model, per_feature_loss, lr_schedule
from exp2_tail import zero_prob
from mech import BatchedSpectralPower, BatchedSignMomentum

N = 200
CONFIGS = [(1.0, 20), (1.5, 24), (1.5, 20)]
SEEDS = list(range(300, 310))
DATA_SEED = 10
STEPS = 10000
BIAS_LR = 3e-3
GRIDS = {"adamw": [3e-4, 1e-3, 3e-3], "muon": [3e-3, 1e-2, 3e-2], "sgd": [1e-3, 3e-3, 1e-2, 3e-2],
         "sign": [1e-4, 3e-4, 1e-3, 3e-3]}
PURE = [("adamw", "adamw", False), ("muon", "muon", False), ("sgd", "sgd", False), ("sign", "sign", False),
        ("adamw_rot", "adamw", True), ("sign_rot", "sign", True)]
SWITCH = [0.02, 0.05, 0.1, 0.3]
# one more LR past the grid edge that some seeds' best LR hit in the first run (pre-registered 2026-12-04)
EXT = {"adamw": [1e-2], "muon": [1e-3], "sgd": [1e-1], "adamw_rot": [1e-2]}
OUT = RESULTS / "mech_rep"


class BatchedNormSGD(BatchedSpectralPower):
    """Exactly mech.py's U S^p V^T with p=1 (Nesterov momentum, rescaled to the Frobenius norm of the polar
    factor), without the SVD: U S V^T = g, so the update is g * sqrt(min(m, n)) / ||g||_F."""
    def __init__(self, p_, lr, momentum=0.95):
        super().__init__(p_, lr, 1.0, momentum)

    @torch.no_grad()
    def step(self, grad, lr_mult):
        self.buf.mul_(self.mu).add_(grad)
        g = grad + self.mu * self.buf
        k = min(g.shape[-2], g.shape[-1]) ** 0.5
        O = g * k / (g.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-12)
        self.p.sub_((self.lr * lr_mult).view(-1, 1, 1) * O)


def make_opt(kind, W, b, lr_vec):
    if kind == "adamw":
        o = BatchedAdamW(W.data, lr_vec)
    elif kind == "muon":
        o = BatchedMuon(W.data, lr_vec)
    elif kind == "sgd":
        o = BatchedNormSGD(W.data, lr_vec)
    elif kind == "sign":
        o = BatchedSignMomentum(W.data, lr_vec)
    else:
        raise ValueError(kind)
    return o, BatchedAdamW(b.data, torch.full_like(lr_vec, BIAS_LR))


def rotation(seed, device):
    g = torch.Generator().manual_seed(7000 + seed)
    Q, R_ = torch.linalg.qr(torch.randn(N, N, generator=g))
    return (Q * torch.sign(torch.diagonal(R_))).to(device)


def run(alpha, m, phases, seed_vec, lrs_per_phase, device, steps, rotate=False):
    """phases: [(kind, start_fraction)]; lrs_per_phase: one LR list (len K) per phase. Fresh optimizer state at
    each switch; the cosine schedule continues on the global step."""
    K = len(seed_vec)
    S = zero_prob(alpha, n=N).to(device)
    W = torch.empty(K, m, N)
    for k, s in enumerate(seed_vec):
        W[k] = torch.randn(m, N, generator=torch.Generator().manual_seed(1000 + s)) * (2 / (m + N)) ** 0.5
    W = W.to(device).requires_grad_(True)
    b = torch.zeros(K, N, device=device).requires_grad_(True)
    imp = torch.ones(N, device=device)
    gen = make_gen(device, DATA_SEED)
    Rt = torch.stack([rotation(s, device).T for s in seed_vec]) if rotate else None
    weff = (lambda V: torch.bmm(V, Rt)) if rotate else (lambda V: V)
    if rotate:
        with torch.no_grad():
            W.copy_(torch.bmm(W, Rt.transpose(1, 2)))
    starts, cur = [int(f * steps) for _, f in phases], -1
    for t in range(steps):
        ph = max(i for i, st in enumerate(starts) if st <= t)
        if ph != cur:
            cur = ph
            optW, optb = make_opt(phases[ph][0], W, b, torch.tensor(lrs_per_phase[ph], dtype=torch.float32, device=device))
        x = sample_batch(1024, N, S, gen, device)
        gW, gb = torch.autograd.grad(loss_per_model(weff(W), b, x, imp).sum(), [W, b])
        lm = lr_schedule(t, steps, 200)
        optW.step(gW, lm); optb.step(gb, lm)
    Weff = weff(W.detach())
    fl = per_feature_loss(Weff, b.detach(), sample_batch(50000, N, S, make_gen(device, 999), device)).cpu().numpy()
    rep = (Weff.norm(dim=1) > 0.5).cpu().numpy()
    return [{"seed": int(s), "lrs": [float(L[k]) for L in lrs_per_phase], "total": float(fl[k].mean()),
             "head_loss": float(fl[k, :N // 4].mean()), "tail_loss": float(fl[k, N // 2:].mean()),
             "tail_rep": int(rep[k, N // 2:].sum())} for k, s in enumerate(seed_vec)]


def best_per_seed(rows, seeds):
    """{seed: row with the lowest total loss over the LR grid}"""
    return {s: min((r for r in rows if r["seed"] == s), key=lambda r: r["total"]) for s in seeds}


def cfg_dir(alpha, m, quick):
    return OUT / f"{'quick_' if quick else ''}a{alpha}_m{m}"


def run_all(device, quick):
    seeds, steps = (SEEDS[:2], 300) if quick else (SEEDS, STEPS)
    for alpha, m in CONFIGS:
        d = cfg_dir(alpha, m, quick); d.mkdir(parents=True, exist_ok=True)
        for name, kind, rot in PURE:
            p = d / f"{name}.json"
            if p.exists():
                print(f"[skip] {d.name}/{p.name}"); continue
            t0 = time.time(); grid = GRIDS[kind]
            sv = [s for _ in grid for s in seeds]; lv = [lr for lr in grid for _ in seeds]
            rows = run(alpha, m, [(kind, 0.0)], sv, [lv], device, steps, rotate=rot)
            save_json(rows, p)
            kept = [r["tail_rep"] for r in best_per_seed(rows, seeds).values()]
            print(f"{d.name} {name:9s} rare kept {np.mean(kept):5.1f} +- {np.std(kept):4.1f}  ({time.time()-t0:.0f}s)", flush=True)
        p = d / "switch.json"
        if p.exists():
            print(f"[skip] {d.name}/switch.json"); continue
        A = best_per_seed(json.load(open(d / "adamw.json")), seeds)
        U = best_per_seed(json.load(open(d / "muon.json")), seeds)
        la, lu = [A[s]["lrs"][0] for s in seeds], [U[s]["lrs"][0] for s in seeds]
        out = {}
        for f in SWITCH:
            t0 = time.time()
            out[str(f)] = run(alpha, m, [("adamw", 0.0), ("muon", f)], seeds, [la, lu], device, steps)
            kept = [r["tail_rep"] for r in out[str(f)]]
            print(f"{d.name} adamw->muon@{f:<4} rare kept {np.mean(kept):5.1f} +- {np.std(kept):4.1f}  ({time.time()-t0:.0f}s)", flush=True)
        save_json(out, p)


def extend(device, quick):
    seeds, steps = (SEEDS[:2], 300) if quick else (SEEDS, STEPS)
    for alpha, m in CONFIGS:
        d = cfg_dir(alpha, m, quick); d.mkdir(parents=True, exist_ok=True)
        for name, kind, rot in PURE:
            if name not in EXT:
                continue
            p = d / f"{name}_ext.json"
            if p.exists():
                print(f"[skip] {d.name}/{p.name}"); continue
            t0 = time.time(); grid = EXT[name]
            rows = run(alpha, m, [(kind, 0.0)], [s for _ in grid for s in seeds], [[lr for lr in grid for _ in seeds]],
                       device, steps, rotate=rot)
            save_json(rows, p)
            print(f"{d.name} {name:9s} extra LR {grid}: rare kept "
                  f"{np.mean([r['tail_rep'] for r in rows]):5.1f}  ({time.time()-t0:.0f}s)", flush=True)


def load_arm(d, name):
    rows = json.load(open(d / f"{name}.json"))
    if (d / f"{name}_ext.json").exists():
        rows += json.load(open(d / f"{name}_ext.json"))
    return rows


def report(quick):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    seeds = SEEDS[:2] if quick else SEEDS
    need, thr = (len(seeds) * 8 + 9) // 10, 5.0          # ">= 8 of 10 seeds"; 5 rare features = 5% of the tail
    names = [p[0] for p in PURE]
    lines, checks, done = ["# Mechanism replication (confirmatory)", ""], {k: [] for k in
              ["HR1", "HR2", "HR3", "HR4", "HR5", "HS1", "HS2"]}, []
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(4.2 * len(CONFIGS), 3.6), sharex=True)
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
    fig3, axes3 = plt.subplots(1, len(CONFIGS), figsize=(4.2 * len(CONFIGS), 3.6))
    for ci, (alpha, m) in enumerate(CONFIGS):
        d = cfg_dir(alpha, m, quick)
        if not all((d / f"{n}.json").exists() for n in names):
            lines.append(f"## alpha={alpha}, m={m}: not finished\n"); continue
        done.append((alpha, m))
        raw = {n: load_arm(d, n) for n in names}
        best = {n: best_per_seed(raw[n], seeds) for n in names}
        kept = {n: np.array([best[n][s]["tail_rep"] for s in seeds]) for n in names}
        lines += [f"## alpha={alpha}, m={m}  (rare = bottom 100 of {N} features; best LR per seed by total loss)", "",
                  "| arm | rare kept | total loss | tail loss | best LRs | LR at grid edge? |", "|---|---|---|---|---|---|"]
        for n, kind, _ in PURE:
            lrs = sorted({best[n][s]["lrs"][0] for s in seeds})
            g = sorted(GRIDS[kind] + (EXT.get(n, []) if (d / f"{n}_ext.json").exists() else []))
            edge = [lr for lr in lrs if np.isclose(lr, g[0]) or np.isclose(lr, g[-1])]
            lines.append(f"| {n} | {kept[n].mean():.1f} ± {kept[n].std():.1f} | {np.mean([best[n][s]['total'] for s in seeds]):.3e} | "
                         f"{np.mean([best[n][s]['tail_loss'] for s in seeds]):.3e} | {lrs} | {'YES ' + str(edge) if edge else 'no'} |")
        wins = lambda a, b: int((kept[a] > kept[b]).sum())
        r = {"HR1": wins("adamw", "muon") >= need, "HR2": wins("adamw", "sgd") >= need,
             "HR3": abs(kept["muon"].mean() - kept["sgd"].mean()) <= thr,
             "HR4": wins("sign", "muon") >= need, "HR5": wins("adamw_rot", "muon") >= need}
        lines += ["", f"- HR1 AdamW > Muon: {wins('adamw','muon')}/{len(seeds)} seeds",
                  f"- HR2 AdamW > momentum SGD: {wins('adamw','sgd')}/{len(seeds)} seeds",
                  f"- HR3 |Muon - SGD| = {abs(kept['muon'].mean()-kept['sgd'].mean()):.1f} rare features (limit {thr:g})",
                  f"- HR4 sign-momentum > Muon: {wins('sign','muon')}/{len(seeds)} seeds",
                  f"- HR5 rotated AdamW > Muon: {wins('adamw_rot','muon')}/{len(seeds)} seeds"]
        ax = axes[ci] if len(CONFIGS) > 1 else axes
        ax.barh(range(len(names)), [kept[n].mean() for n in names], xerr=[kept[n].std() for n in names],
                color="0.8", edgecolor="black", capsize=3)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names if ci == 0 else [], fontsize=8); ax.invert_yaxis()
        ax.set_title(f"alpha={alpha}, m={m}", fontsize=9); ax.set_xlabel("rare features kept (of 100)")
        # frontier: every (arm, LR) point, seed-averaged
        a3 = axes3[ci] if len(CONFIGS) > 1 else axes3
        for (n, kind, _), mk in zip(PURE, "osD^vx"):
            pts = [(np.mean([x["total"] for x in raw[n] if x["lrs"][0] == lr]),
                    np.mean([x["tail_loss"] for x in raw[n] if x["lrs"][0] == lr])) for lr in sorted({x["lrs"][0] for x in raw[n]})]
            a3.plot(*zip(*pts), color="black", marker=mk, ms=4, lw=.8, mfc="white", label=n)
        a3.set_xscale("log"); a3.set_yscale("log"); a3.set_title(f"alpha={alpha}, m={m}", fontsize=9)
        a3.set_xlabel("total loss"); a3.set_ylabel("rare-feature loss")
        if ci == 0:
            a3.legend(fontsize=7)
        if (d / "switch.json").exists():
            sw = json.load(open(d / "switch.json"))
            stale = [s_ for s_, x in zip(seeds, sw[str(SWITCH[0])]) if
                     not np.isclose(x["lrs"][0], best["adamw"][s_]["lrs"][0]) or not np.isclose(x["lrs"][1], best["muon"][s_]["lrs"][0])]
            if stale:
                lines.append(f"\nNote: the switch runs used each seed's best LRs from the first grid; with the extended grid "
                             f"the best AdamW or Muon LR changed for seeds {stale}.")
            ks = {f: np.array([x["tail_rep"] for x in sw[str(f)]]) for f in SWITCH}
            tot = {f: np.mean([x["total"] for x in sw[str(f)]]) for f in SWITCH}
            r["HS1"] = ks[0.3].mean() >= 0.9 * kept["adamw"].mean()
            r["HS2"] = ks[0.02].mean() < ks[0.3].mean()
            lines += ["", "| schedule | rare kept | total loss |", "|---|---|---|",
                      f"| pure AdamW | {kept['adamw'].mean():.1f} ± {kept['adamw'].std():.1f} | {np.mean([best['adamw'][s]['total'] for s in seeds]):.3e} |"]
            lines += [f"| AdamW -> Muon at {int(f*100)}% | {ks[f].mean():.1f} ± {ks[f].std():.1f} | {tot[f]:.3e} |" for f in SWITCH]
            lines += [f"| pure Muon | {kept['muon'].mean():.1f} ± {kept['muon'].std():.1f} | {np.mean([best['muon'][s]['total'] for s in seeds]):.3e} |",
                      "", f"- HS1 switch at 30% keeps >= 90% of AdamW's rare features: {ks[0.3].mean():.1f} vs {0.9*kept['adamw'].mean():.1f}",
                      f"- HS2 switch at 2% keeps fewer than at 30%: {ks[0.02].mean():.1f} vs {ks[0.3].mean():.1f}"]
            ax2.plot([100 * f for f in SWITCH], [ks[f].mean() / kept["adamw"].mean() for f in SWITCH], color="black",
                     ls=["-", "--", ":"][ci], marker="o", label=f"alpha={alpha}, m={m}")
        for k, v in r.items():
            checks[k].append(v)
        lines.append("")
    ok = lambda L: ("PASS" if all(L) else "FAIL") + f" ({sum(L)}/{len(L)} configs)" if L else "n/a"
    desc = {"HR1": "AdamW keeps more rare features than Muon", "HR2": "AdamW keeps more than momentum SGD",
            "HR3": "Muon ~ momentum SGD (spectral flattening is not the cause)",
            "HR4": "sign-momentum keeps more than Muon (element-wise normalization protects)",
            "HR5": "rotated AdamW still keeps more than Muon (not just basis alignment)",
            "HS1": "AdamW->Muon at 30% keeps >= 90% of AdamW's rare features",
            "HS2": "switching at 2% loses more than at 30% (early lock-in)"}
    lines += ["## Pre-registered verdicts (each must hold in every config)", ""]
    lines += [f"- {k} {desc[k]}: {ok(v)}" for k, v in checks.items()]
    lines.append(f"\n[{len(done)}/{len(CONFIGS)} configs finished, {len(seeds)} seeds each]")
    text = "\n".join(lines); print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "quick_" if quick else ""
    (OUT / f"{tag}REPORT.md").write_text(text + "\n", encoding="utf-8")
    FIGS.mkdir(exist_ok=True)
    fig.suptitle("Which optimizer ingredient protects rare features? (10 fresh seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGS / f"{tag}mech_rep_family.png", dpi=150)
    ax2.axhline(1, color="0.5", lw=.8); ax2.set_xscale("log"); ax2.set_xticks([2, 5, 10, 30])
    ax2.set_xticklabels(["2", "5", "10", "30"]); ax2.minorticks_off()
    ax2.set_xlabel("switch AdamW -> Muon at (% of training)"); ax2.set_ylabel("rare kept / pure AdamW")
    ax2.legend(fontsize=8); fig2.tight_layout(); fig2.savefig(FIGS / f"{tag}mech_rep_switch.png", dpi=150)
    fig3.suptitle("Rare-feature loss vs total loss, every optimizer x LR", fontsize=10)
    fig3.tight_layout(); fig3.savefig(FIGS / f"{tag}mech_rep_frontier.png", dpi=150)
    print("figures:", FIGS / f"{tag}mech_rep_family.png", FIGS / f"{tag}mech_rep_switch.png", FIGS / f"{tag}mech_rep_frontier.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "extend", "report"])
    ap.add_argument("--device", default="auto"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "report":
        return report(a.quick)
    device = get_device(a.device)
    banner("mechanism replication" + (" - LR grid extension" if a.what == "extend" else ""), device)
    (extend if a.what == "extend" else run_all)(device, a.quick)
    report(a.quick)


if __name__ == "__main__":
    main()
