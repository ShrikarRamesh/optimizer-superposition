"""
Exp 1 — Toy models of superposition: AdamW vs Muon (classic setting).

Model (Elhage et al., 2022):  h = W x,  x' = ReLU(W^T h + b)
  x in R^n, feature i is 0 with prob S_i, else U[0,1].  Loss = sum_i I_i (x_i - x'_i)^2.

Many models (LR grid x seeds) are trained in parallel as one batched tensor, with
hand-written AdamW and Muon so each model gets its own learning rate. Runs on CUDA or CPU.

  python toy_superposition.py            # full grid  -> results/exp1_classic.json
  python toy_superposition.py --quick    # smoke test
"""
import argparse, math, time
import torch
from common import get_device, make_gen, add_common_args, out_path, already_done, save_json, banner

# ----------------------------------------------------------------------------- data
def sample_batch(batch, n, S, gen, device):
    """S: float, or (n,) tensor of per-feature zero-probabilities (on `device`)."""
    x = torch.rand(batch, n, generator=gen, device=device)
    keep = torch.rand(batch, n, generator=gen, device=device) >= S
    return x * keep


# ----------------------------------------------------------------------------- model
def forward(W, b, x):
    # W: (K, m, n), b: (K, n), x: (B, n) -> (K, B, n)
    h = torch.einsum("kmn,bn->kbm", W, x)
    return torch.relu(torch.einsum("kmn,kbm->kbn", W, h) + b[:, None, :])


def loss_per_model(W, b, x, imp):
    out = forward(W, b, x)
    return ((out - x[None]) ** 2 * imp[None, None, :]).sum(-1).mean(-1)  # (K,)


@torch.no_grad()
def chunked_eval_loss(W, b, x_eval, imp, chunk=4096):
    tot = torch.zeros(W.shape[0], device=W.device)
    for i in range(0, x_eval.shape[0], chunk):
        xb = x_eval[i:i + chunk]
        tot += loss_per_model(W, b, xb, imp) * xb.shape[0]
    return tot / x_eval.shape[0]


@torch.no_grad()
def per_feature_loss(W, b, x_eval, chunk=4096):
    """Unweighted per-feature MSE, (K, n)."""
    tot = torch.zeros(W.shape[0], W.shape[2], device=W.device)
    for i in range(0, x_eval.shape[0], chunk):
        xb = x_eval[i:i + chunk]
        tot += ((forward(W, b, xb) - xb[None]) ** 2).sum(1)
    return tot / x_eval.shape[0]


# ----------------------------------------------------------------------------- optimizers
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G, steps=5, eps=1e-7):
    """Batched quintic Newton-Schulz orthogonalization (Jordan et al., 2024). G: (K, r, c)."""
    a, b, c = NS_COEFFS
    X = G / (G.flatten(1).norm(dim=1)[:, None, None] + eps)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-1, -2)
    for _ in range(steps):
        A = X @ X.transpose(-1, -2)
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-1, -2)
    return X


class BatchedAdamW:
    def __init__(self, p, lr, betas=(0.9, 0.999), eps=1e-8, wd=0.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd = p, lr, *betas, eps, wd
        self.m, self.v, self.t = torch.zeros_like(p), torch.zeros_like(p), 0

    @torch.no_grad()
    def step(self, grad, lr_mult):
        self.t += 1
        self.m.mul_(self.b1).add_(grad, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(grad, grad, value=1 - self.b2)
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        lr = (self.lr * lr_mult).view(-1, *([1] * (self.p.dim() - 1)))
        if self.wd:
            self.p.mul_(1 - lr * self.wd)
        self.p.sub_(lr * mh / (vh.sqrt() + self.eps))


class BatchedMuon:
    """Muon for (K, r, c) matrices: Nesterov momentum -> Newton-Schulz -> scaled step."""
    def __init__(self, p, lr, momentum=0.95, wd=0.0):
        self.p, self.lr, self.mu, self.wd = p, lr, momentum, wd
        self.buf = torch.zeros_like(p)
        r, c = p.shape[-2:]
        self.scale = max(1.0, r / c) ** 0.5

    @torch.no_grad()
    def step(self, grad, lr_mult):
        self.buf.mul_(self.mu).add_(grad)
        g = grad + self.mu * self.buf  # nesterov
        O = newton_schulz(g)
        lr = (self.lr * lr_mult).view(-1, 1, 1)
        if self.wd:
            self.p.mul_(1 - lr * self.wd)
        self.p.sub_(lr * self.scale * O)


def lr_schedule(t, steps, warmup):
    return min(1.0, (t + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * t / steps))


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def metrics(W, b, x_eval, imp):
    """Per-model superposition metrics. W: (K, m, n)."""
    K, m, n = W.shape
    L = chunked_eval_loss(W, b, x_eval, imp)
    norms = W.norm(dim=1)                                  # (K, n)
    represented = (norms > 0.5).float()
    Wn = W / (norms[:, None, :] + 1e-8)
    G = torch.einsum("kmi,kmj->kij", Wn, W) ** 2           # (W_hat_i . W_j)^2
    diag = torch.diagonal(G, dim1=1, dim2=2)
    interference = G.sum(-1) - diag
    rep_cnt = represented.sum(1).clamp(min=1)
    mean_interf = (interference * represented).sum(1) / rep_cnt
    D_i = norms ** 2 / (G.sum(-1) + 1e-8)                  # Elhage feature dimensionality
    dims_per_feature = m / (W.flatten(1) ** 2).sum(1)      # D* = m / ||W||_F^2
    in_sup = ((D_i < 0.9).float() * represented).sum(1) / rep_cnt
    s = torch.linalg.svdvals(W)
    p = s / s.sum(1, keepdim=True)
    eff_rank = torch.exp(-(p * torch.log(p + 1e-12)).sum(1))
    return {"loss": L, "n_represented": represented.sum(1), "mean_interference": mean_interf,
            "dims_per_feature": dims_per_feature, "frac_in_superposition": in_sup, "eff_rank": eff_rank}


# ----------------------------------------------------------------------------- training
def train(opt_name, S, lrs, seeds, n=20, m=5, steps=10000, batch=1024, warmup=200,
          log_every=250, eval_size=20000, imp=None, data_seed=None, bias_lr=None,
          device=torch.device("cpu"), keep_weights=True, muon_momentum=0.95):
    """Train len(lrs)*len(seeds) models in parallel. S: float or (n,) tensor of zero-probs."""
    K = len(lrs) * len(seeds)
    lr_vec = torch.tensor([lr for lr in lrs for _ in seeds], dtype=torch.float32, device=device)
    seed_vec = [s for _ in lrs for s in seeds]
    imp = (0.9 ** torch.arange(n, dtype=torch.float32) if imp is None else imp).to(device)
    S_dev = S.to(device) if torch.is_tensor(S) else S

    W = torch.empty(K, m, n)
    for k, s in enumerate(seed_vec):  # init on CPU with fixed seeds -> identical across devices
        g = torch.Generator().manual_seed(1000 + s)
        W[k] = torch.randn(m, n, generator=g) * (2 / (m + n)) ** 0.5
    W = W.to(device).requires_grad_(True)
    b = torch.zeros(K, n, device=device).requires_grad_(True)

    if opt_name == "adamw":
        optW = BatchedAdamW(W.data, lr_vec)
        optb = BatchedAdamW(b.data, lr_vec if bias_lr is None else torch.full_like(lr_vec, bias_lr))
    elif opt_name == "muon":
        optW = BatchedMuon(W.data, lr_vec, momentum=muon_momentum)
        optb = BatchedAdamW(b.data, torch.full_like(lr_vec, 3e-3 if bias_lr is None else bias_lr))
    else:
        raise ValueError(opt_name)

    if data_seed is None:
        data_seed = 7 if torch.is_tensor(S) else int(float(S) * 1e6) + 7
    data_gen = make_gen(device, data_seed)
    x_eval = sample_batch(eval_size, n, S_dev, make_gen(device, 12345), device)

    traj = []
    for t in range(steps + 1):
        if t % log_every == 0 or t == steps:
            mt = metrics(W.detach(), b.detach(), x_eval, imp)
            traj.append({"step": t, **{k: v.tolist() for k, v in mt.items()}})
        if t == steps:
            break
        x = sample_batch(batch, n, S_dev, data_gen, device)
        L = loss_per_model(W, b, x, imp).sum()
        gW, gb = torch.autograd.grad(L, [W, b])
        lm = lr_schedule(t, steps, warmup)
        optW.step(gW, lm)
        optb.step(gb, lm)

    out = {"opt": opt_name, "S": S.tolist() if torch.is_tensor(S) else S,
           "lrs": lr_vec.tolist(), "seeds": seed_vec, "traj": traj}
    if keep_weights:
        out["W_final"] = W.detach().cpu().tolist()
        out["b_final"] = b.detach().cpu().tolist()
    out["_W"], out["_b"] = W.detach(), b.detach()  # in-memory only (stripped before saving)
    return out


def strip(run):
    return {k: v for k, v in run.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- main
def main():
    ap = add_common_args(argparse.ArgumentParser())
    args = ap.parse_args()
    device = get_device(args.device)
    path = out_path("exp1_classic.json", args.quick)
    if already_done(path, args.force):
        return
    banner("Exp 1: classic toy superposition", device)

    sparsities, seeds, steps = [0.0, 0.7, 0.9, 0.97, 0.99, 0.999], [0, 1, 2], 10000
    grids = {"adamw": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2], "muon": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]}
    if args.quick:
        sparsities, seeds, steps = [0.9], [0], 300

    runs = []
    for S in sparsities:
        for opt in ["adamw", "muon"]:
            t0 = time.time()
            runs.append(strip(train(opt, S, grids[opt], seeds, steps=steps, device=device)))
            print(f"S={S:<6} {opt:<6} best final loss={min(runs[-1]['traj'][-1]['loss']):.5f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
    save_json(runs, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
