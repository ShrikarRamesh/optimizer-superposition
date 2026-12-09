"""
Derived numbers quoted in the paper, recomputed from existing result files only (no training).

  python analysis_derived.py   -> results/derived_numbers.md  (and prints any mismatch with the paper)

(1) Exp 5: capacity m at which each optimizer keeps half of the rare features (linear interpolation in log m
    between grid widths), alpha 1.0 and 1.5; ratio Muon/AdamW - 1; 95% seed-bootstrap interval
    (2000 resamples, seeds resampled in pairs, i.e. the same seed index for both optimizers).
(2) Mechanism replication: change in rare features kept under rotation, AdamW and sign-momentum
    (unrotated minus rotated; best LR per seed by total loss, as in mech_rep.py).
(3) Exp 5: Muon/AdamW rare-feature (tail) loss ratio at m = 32, 48, 64 for alpha 1.5.

Caveat for the LM comparison (not computed here): AdamW at 0.004 has worse total loss than at 0.003, so it may be
under-tuned for the matrices; both AdamW baselines have a caveat (see results/lm/MATCHED_BASELINE.md).
"""
import glob, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
RES = ROOT / "results"
BOOT, BOOT_SEED = 2000, 0

# paper numbers: (value, lo, hi) where an interval is quoted
PAPER_HALF = {1.0: (9.0, 7.4, 10.4), 1.5: (14.0, 12.2, 15.6)}
PAPER_ROT_ADAMW = {(1.0, 20): 13.3, (1.5, 24): 1.2, (1.5, 20): 10.3}
PAPER_RATIO = {32: 1.108, 48: 1.043, 64: 1.059}

mismatches = []


def check(label, ours, paper, tol):
    ok = abs(ours - paper) <= tol
    if not ok:
        mismatches.append(f"MISMATCH {label}: ours {ours:.4g}, paper {paper:.4g} (tolerance {tol:g})")
    return "ok" if ok else "MISMATCH"


# ---------------------------------------------------------------------------------------------- Exp 5
def load_exp5():
    out = {}
    for p in sorted(glob.glob(str(RES / "exp5" / "n*_m*_a*.json"))):
        r = json.load(open(p))
        a = np.array([x["tail_rep"] for x in r["adamw"]["by_total"]], float)
        u = np.array([x["tail_rep"] for x in r["muon"]["by_total"]], float)
        ta = np.array([x["tail_loss"] for x in r["adamw"]["by_total"]], float)
        tu = np.array([x["tail_loss"] for x in r["muon"]["by_total"]], float)
        out[(r["alpha"], r["m"])] = dict(A=a, U=u, ta=ta, tu=tu, nt=r["n"] - r["n"] // 2)
    return out


def half_width(ms, kept, half):
    """smallest m where the curve crosses `half` going up; linear in log m between grid points."""
    ms = np.asarray(ms, float)
    for i in range(1, len(ms)):
        if kept[i - 1] < half <= kept[i]:
            t = (half - kept[i - 1]) / (kept[i] - kept[i - 1])
            return float(np.exp(np.log(ms[i - 1]) + t * (np.log(ms[i]) - np.log(ms[i - 1]))))
    return float("nan")


def section1(e5, L):
    L += ["## 1. Capacity at which each optimizer keeps half of the rare features (Exp 5, n=200, rare = 100)", ""]
    L += ["Curve = mean over seeds of rare features kept (best LR per seed by total loss), crossing at 50; "
          f"interpolated linearly in log m. 95% interval: {BOOT} bootstrap resamples, seeds resampled in pairs.", "",
          "| alpha | m_half AdamW | m_half Muon | Muon/AdamW - 1 | 95% interval | paper | check |", "|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(BOOT_SEED)
    for alpha in (1.0, 1.5):
        ms = sorted(m for (a, m) in e5 if a == alpha)
        A = np.stack([e5[(alpha, m)]["A"] for m in ms], 1)      # (seeds, m)
        U = np.stack([e5[(alpha, m)]["U"] for m in ms], 1)
        half = e5[(alpha, ms[0])]["nt"] / 2
        ha, hu = half_width(ms, A.mean(0), half), half_width(ms, U.mean(0), half)
        est = (hu / ha - 1) * 100
        S = A.shape[0]; bs = []
        for _ in range(BOOT):
            ix = rng.integers(0, S, S)
            x, y = half_width(ms, A[ix].mean(0), half), half_width(ms, U[ix].mean(0), half)
            bs.append((y / x - 1) * 100)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        pv, plo, phi = PAPER_HALF[alpha]
        # "about 9% / 14%": allow 1 point; interval ends allow 0.3 point
        c = [check(f"alpha {alpha} ratio", est, pv, 1.0), check(f"alpha {alpha} CI low", lo, plo, 0.3),
             check(f"alpha {alpha} CI high", hi, phi, 0.3)]
        L.append(f"| {alpha} | {ha:.2f} | {hu:.2f} | {est:+.1f}% | {lo:.1f} to {hi:.1f} | ~{pv:g}%, {plo} to {phi} | "
                 f"{'ok' if all(x == 'ok' for x in c) else 'MISMATCH'} |")
    L.append("")


def section3(e5, L):
    L += ["## 3. Muon/AdamW rare-feature (tail) loss ratio, alpha 1.5 (mean over seeds of per-seed ratios)", "",
          "| m | ratio | paper | check |", "|---|---|---|---|"]
    for m, pv in PAPER_RATIO.items():
        r = e5[(1.5, m)]; ratio = float(np.mean(r["tu"] / r["ta"]))
        L.append(f"| {m} | {ratio:.3f} | {pv:.3f} | {check(f'ratio m={m}', ratio, pv, 0.0006)} |")
    L.append("")


# ---------------------------------------------------------------------------------------------- mechanism
def load_arm(d, name):
    rows = json.load(open(d / f"{name}.json"))
    if (d / f"{name}_ext.json").exists():
        rows += json.load(open(d / f"{name}_ext.json"))
    return rows


def kept_best(rows):
    seeds = sorted({r["seed"] for r in rows})
    return np.array([min((r for r in rows if r["seed"] == s), key=lambda r: r["total"])["tail_rep"] for s in seeds], float)


def section2(L):
    L += ["## 2. Change in rare features kept under rotation (mech_rep, 10 seeds, best LR per seed)", "",
          "Change = rotated minus unrotated, in rare features kept (of 100). Paper quotes AdamW only: loses 13.3, 1.2, 10.3.", "",
          "| config | AdamW | AdamW rotated | AdamW change | paper | sign-momentum | sign rotated | sign change | check |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (alpha, m) in [(1.0, 20), (1.5, 24), (1.5, 20)]:
        d = RES / "mech_rep" / f"a{alpha}_m{m}"
        k = {n: kept_best(load_arm(d, n)).mean() for n in ("adamw", "adamw_rot", "sign", "sign_rot")}
        ca, cs = k["adamw_rot"] - k["adamw"], k["sign_rot"] - k["sign"]
        pv = PAPER_ROT_ADAMW[(alpha, m)]
        c = check(f"AdamW rotation change a{alpha} m{m}", -ca, pv, 0.05)
        L.append(f"| alpha {alpha}, m {m} | {k['adamw']:.1f} | {k['adamw_rot']:.1f} | {ca:+.1f} | -{pv} | "
                 f"{k['sign']:.1f} | {k['sign_rot']:.1f} | {cs:+.1f} | {c} |")
    L.append("")


def main():
    e5 = load_exp5()
    L = ["# Derived numbers (recomputed from existing result files)", "",
         "Generated by `analysis_derived.py`; reads only `results/exp5/*.json` and `results/mech_rep/*`.", ""]
    section1(e5, L); section2(L); section3(e5, L)
    L += ["## Comparison with the paper", ""] + (mismatches if mismatches else ["All numbers agree with the paper within tolerance."])
    L += ["", "Caveat (LM comparison): AdamW at 0.004 has worse total loss than at 0.003, so it may be under-tuned for the "
          "matrices; each AdamW baseline has a caveat. See `results/lm/MATCHED_BASELINE.md`."]
    text = "\n".join(L)
    print(text)
    (RES / "derived_numbers.md").write_text(text + "\n", encoding="utf-8")
    if mismatches:
        print("\n" + "\n".join(mismatches))


if __name__ == "__main__":
    main()
