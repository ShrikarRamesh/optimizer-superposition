"""
Environment check: Python/torch/CUDA, GPU correctness test, and a speed benchmark that
estimates how long the experiments will take on this machine.

  python check_env.py                  # report (exit 0 even without GPU)
  python check_env.py --require-cuda   # exit 1 if no working CUDA (used by setup)
"""
import argparse, platform, sys, time
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args()

    print(f"Python      : {sys.version.split()[0]} ({platform.system()} {platform.release()})")
    print(f"torch       : {torch.__version__}")
    print(f"built CUDA  : {torch.version.cuda}")
    ok = torch.cuda.is_available()
    print(f"CUDA usable : {ok}")
    if not ok:
        msg = ("No working CUDA. Likely causes: (1) CPU-only torch installed (re-run setup), "
               "(2) NVIDIA driver missing/old (run nvidia-smi), (3) running inside a VM without GPU.")
        print(msg)
        if args.require_cuda:
            sys.exit(1)
    else:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU         : {p.name} | {p.total_memory / 2**30:.1f} GB | compute {p.major}.{p.minor}")

    # correctness: batched Newton-Schulz on GPU must match CPU
    from toy_superposition import newton_schulz, train
    g = torch.Generator().manual_seed(0)
    G = torch.randn(8, 20, 200, generator=g)
    ref = newton_schulz(G.double()).float()
    dev = torch.device("cuda" if ok else "cpu")
    out = newton_schulz(G.to(dev)).cpu()
    err = (out - ref).abs().max().item()
    print(f"Newton-Schulz max abs diff vs float64 CPU: {err:.2e} ({'OK' if err < 1e-3 else 'CHECK'})")

    if args.no_bench:
        return
    # benchmark: Exp-4-sized batch (n=200, m=20, 6 LRs x 10 seeds = 60 models), 300 steps
    from exp2_tail import zero_prob
    S = zero_prob(1.5, n=200)
    train("muon", S, [1e-2] * 6, list(range(10)), n=200, m=20, steps=20, log_every=20,
          imp=torch.ones(200), device=dev, keep_weights=False)  # warm-up
    if ok:
        torch.cuda.synchronize()
    t0 = time.time()
    train("muon", S, [1e-2] * 6, list(range(10)), n=200, m=20, steps=300, log_every=300,
          imp=torch.ones(200), device=dev, keep_weights=False)
    if ok:
        torch.cuda.synchronize()
    per_step = (time.time() - t0) / 300
    # Exp 4: 22 configs x 2 optimizers x 10k steps; smaller n are faster, so this is an upper bound
    est_h = per_step * 10000 * 2 * 22 / 3600
    print(f"Benchmark   : {per_step*1000:.2f} ms/step (60 models, n=200, m=20) on {dev}")
    print(f"Estimate    : Exp 4 (main sweep) <= ~{est_h:.1f} h; Exps 1-3 are much shorter.")


if __name__ == "__main__":
    main()
