"""
Transformer phase: does Muon vs AdamW change loss on RARE vs FREQUENT tokens in small GPTs,
and does that depend on model capacity (width)?  Pre-registered in HYPOTHESES.md.

Data: FineWeb (GPT-2 tokens, pre-tokenized by the modded-nanogpt project) from Hugging Face
kjj0/fineweb10B-gpt2: 1 train shard (~100M tokens) + val shard, ~400 MB download.
Token-frequency buckets (computed from the train shard): HEAD / MID / TAIL = token types covering the
first / second / last third of all token occurrences (same split as arXiv 2605.21803).

Arms (everything identical except the optimizer of the hidden 2D matrices):
  adamw : AdamW on all parameters
  muon  : Muon on attention + MLP weight matrices; AdamW (same LR as the adamw arm) on embeddings/norms
No weight decay in either arm (weight decay itself changes feature geometry).

  python lm.py download                 # once (~400 MB)
  python lm.py sweep                    # stage 1: LR sweep at width 256 (6 short runs)
  python lm.py main                     # stage 2: widths 128/256/512 x {adamw, muon}, best LRs
  python lm.py seeds                    # stage 3: second seed of stage 2
  python lm.py report                   # tables + figures
  add --synthetic to any command to run on fake Zipf data (code test, no download)
Every run checkpoints every 250 steps and resumes automatically; finished runs are skipped.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_fineweb"
RUNS = ROOT / "results" / "lm"
FIGS = ROOT / "figures"
VOCAB = 50257
REPO = "kjj0/fineweb10B-gpt2"
FILES = {"val": "fineweb_val_000000.bin", "train": "fineweb_train_000001.bin"}
MAGIC = 20240520

# ----------------------------------------------------------------------------- data
def download():
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("pip install huggingface_hub  (run_lm.bat does this for you)")
    DATA.mkdir(exist_ok=True)
    for f in FILES.values():
        if (DATA / f).exists():
            print(f"[skip] {f} already downloaded"); continue
        print(f"downloading {f} (~200 MB) ...", flush=True)
        hf_hub_download(repo_id=REPO, filename=f, repo_type="dataset", local_dir=str(DATA))
    print("data ready in", DATA)


def make_synthetic():
    """Fake Zipf-distributed tokens in the same .bin format (for testing the code without a download)."""
    d = ROOT / "data_synthetic"; d.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    p = 1.0 / np.arange(1, VOCAB + 1) ** 1.1; p /= p.sum()
    for split, n in [("val", 2_000_000), ("train", 6_000_000)]:
        path = d / FILES[split]
        if path.exists():
            continue
        toks = rng.choice(VOCAB, size=n, p=p).astype(np.uint16)
        # inject local structure: repeat-previous-token pattern so there is something to learn
        toks[1::7] = toks[0::7][: len(toks[1::7])]
        hdr = np.zeros(256, dtype=np.int32); hdr[0], hdr[1], hdr[2] = MAGIC, 1, n
        with open(path, "wb") as f:
            f.write(hdr.tobytes()); f.write(toks.tobytes())
    return d


def load_bin(path):
    hdr = np.fromfile(path, dtype=np.int32, count=256)
    if hdr[0] != MAGIC:
        sys.exit(f"{path}: unexpected header (magic {hdr[0]}). Delete it and run 'download' again.")
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(hdr[2]),))


def freq_buckets(train, data_dir):
    cache = data_dir / "token_freq.npz"
    if cache.exists():
        z = np.load(cache); return z["counts"], z["bucket"]
    counts = np.bincount(np.asarray(train), minlength=VOCAB).astype(np.int64)
    order = np.argsort(-counts)
    cum = np.cumsum(counts[order]) / counts.sum()
    bucket = np.full(VOCAB, 2, dtype=np.int8)                 # 0=HEAD 1=MID 2=TAIL
    bucket[order[cum <= 1 / 3]] = 0
    bucket[order[(cum > 1 / 3) & (cum <= 2 / 3)]] = 1
    np.savez(cache, counts=counts, bucket=bucket)
    return counts, bucket


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, d, layers, seq):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, d)
        self.wpe = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([Block(d, max(1, d // 64)) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        for n_, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * layers) if n_.endswith(("proj.weight", "out.weight")) else 0.02
                nn.init.normal_(p, 0, std)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.wte.weight.T           # tied head (AdamW in both arms)

    def hidden_matrices(self):
        return [p for n_, p in self.named_parameters() if p.dim() == 2 and n_.startswith("blocks.")]


# ----------------------------------------------------------------------------- Muon
def newton_schulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16 if G.is_cuda else torch.float32)
    X = X / (X.norm() + 1e-7)
    tr = X.size(0) > X.size(1)
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tr else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                u = newton_schulz5(p.grad.add(buf, alpha=g["momentum"]))
                p.add_(u, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


# ----------------------------------------------------------------------------- train / eval
def lr_mult(step, total, warmup=200, cooldown=0.3):
    if step < warmup:
        return (step + 1) / warmup
    if step > total * (1 - cooldown):
        return max(0.0, (total - step) / (total * cooldown))
    return 1.0


def get_batch(data, bsz, seq, rng, device):
    ix = rng.integers(0, len(data) - seq - 1, size=bsz)
    x = np.stack([data[i:i + seq] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + seq] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, val, seq, device, n_tokens, bucket, counts, amp):
    """Per-target-token loss on a fixed slice of val -> totals per bucket and per log-frequency bin."""
    model.eval()
    nb = 12
    edges = np.logspace(0, np.log10(max(counts.max(), 10) + 1), nb + 1)
    tok_bin = np.clip(np.digitize(np.maximum(counts, 1), edges) - 1, 0, nb - 1)
    bucket_t = torch.from_numpy(bucket.astype(np.int64)).to(device)
    bin_t = torch.from_numpy(tok_bin.astype(np.int64)).to(device)
    sums = torch.zeros(3, device=device, dtype=torch.float64); cnt = torch.zeros(3, device=device, dtype=torch.float64)
    bsum = torch.zeros(nb, device=device, dtype=torch.float64); bcnt = torch.zeros(nb, device=device, dtype=torch.float64)
    n_seq = max(1, n_tokens // seq)
    for i in range(0, n_seq, 16):
        rows = range(i, min(n_seq, i + 16))
        x = torch.from_numpy(np.stack([val[r * seq:(r + 1) * seq] for r in rows]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([val[r * seq + 1:(r + 1) * seq + 1] for r in rows]).astype(np.int64)).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        l = F.cross_entropy(logits.float().reshape(-1, VOCAB), y.reshape(-1), reduction="none").double()
        yb, ybin = bucket_t[y.reshape(-1)], bin_t[y.reshape(-1)]
        sums.index_add_(0, yb, l); cnt.index_add_(0, yb, torch.ones_like(l))
        bsum.index_add_(0, ybin, l); bcnt.index_add_(0, ybin, torch.ones_like(l))
    model.train()
    s, c, bs, bc = (t.cpu().numpy() for t in (sums, cnt, bsum, bcnt))
    return {"loss": float(s.sum() / c.sum()), "head": float(s[0] / c[0]), "mid": float(s[1] / c[1]),
            "tail": float(s[2] / c[2]), "bucket_tokens": c.tolist(),
            "bin_edges": edges.tolist(), "bin_loss": (bs / np.maximum(bc, 1)).tolist(), "bin_tokens": bc.tolist()}


def train_run(name, opt, d, layers, tokens, lr_adam, lr_muon, seed, data_dir, device, seq=512,
              micro=16, accum=2, log_every=100, ckpt_every=250, eval_tokens=4_000_000, switch_frac=None):
    """opt: adamw | muon | switch. 'switch' = AdamW on everything (lr_adam) until switch_frac of training,
    then the hidden matrices move to Muon (lr_muon, fresh state); embeddings/norms stay on the same AdamW."""
    out = RUNS / name
    if (out / "result.json").exists():
        print(f"[skip] {name} finished"); return json.load(open(out / "result.json"))
    out.mkdir(parents=True, exist_ok=True)
    train, val = load_bin(data_dir / FILES["train"]), load_bin(data_dir / FILES["val"])
    counts, bucket = freq_buckets(train, data_dir)
    torch.manual_seed(seed)
    model = GPT(d, layers, seq).to(device)
    hidden = model.hidden_matrices(); hid_ids = {id(p) for p in hidden}
    other = [p for p in model.parameters() if id(p) not in hid_ids]
    steps = max(1, tokens // (seq * micro * accum))
    sw_step = int(switch_frac * steps) if opt == "switch" else None
    adam = lambda ps, lr: torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)

    def build(phase):
        if opt == "adamw":
            return [adam(model.parameters(), lr_adam)]
        if opt == "muon" or phase == 1:
            return [adam(other, lr_adam), Muon(hidden, lr=lr_muon)]
        return [adam(other, lr_adam), adam(hidden, lr_adam)]       # switch, phase 0 (= AdamW on everything)

    amp = device.type == "cuda"
    step, curve = 0, []
    ck = out / "ckpt.pt"
    s = torch.load(ck, map_location=device, weights_only=False) if ck.exists() else None
    if s:
        step = s["step"]
    phase = 1 if (sw_step is not None and step >= sw_step) else 0
    opts = build(phase)
    base = [[g["lr"] for g in o.param_groups] for o in opts]
    if s:
        model.load_state_dict(s["model"]); [o.load_state_dict(sd) for o, sd in zip(opts, s["opts"])]
        curve = s["curve"]
        print(f"[resume] {name} from step {step}/{steps}")
    rng = np.random.default_rng(seed * 1000 + step)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"=== {name}: {opt} d={d} L={layers} params={nparams/1e6:.1f}M steps={steps} "
          f"({tokens/1e6:.0f}M tokens) lr_adam={lr_adam} lr_muon={lr_muon}", flush=True)
    t0, last = time.time(), step
    while step < steps:
        if sw_step is not None and phase == 0 and step >= sw_step:
            phase = 1; opts[1] = Muon(hidden, lr=lr_muon); base[1] = [lr_muon]
            print(f"  {name}: switched hidden matrices AdamW -> Muon at step {step}", flush=True)
        m = lr_mult(step, steps)
        for o, bl in zip(opts, base):
            for g, b_ in zip(o.param_groups, bl):
                g["lr"] = b_ * m
        tot = 0.0
        for _ in range(accum):
            x, y = get_batch(train, micro, seq, rng, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x).float().reshape(-1, VOCAB), y.reshape(-1)) / accum
            loss.backward(); tot += loss.item()
        for o in opts:
            o.step()
        model.zero_grad(set_to_none=True)
        step += 1
        if not math.isfinite(tot):
            sys.exit(f"{name}: loss became NaN/inf at step {step} (LR too high?)")
        if step % log_every == 0 or step == steps:
            el = time.time() - t0; rate = (step - last) / max(el, 1e-9)
            eta = (steps - step) / max(rate, 1e-9) / 60
            curve.append([step, tot])
            print(f"  {name} step {step}/{steps} train_loss {tot:.4f}  {rate*seq*micro*accum/1e3:.0f}k tok/s  ETA {eta:.1f} min",
                  flush=True)
        if step % ckpt_every == 0 and step < steps:
            torch.save({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "step": step,
                        "curve": curve}, ck)
    ev = evaluate(model, val, seq, device, eval_tokens, bucket, counts, amp)
    res = {"name": name, "opt": opt, "d": d, "layers": layers, "tokens": tokens, "lr_adam": lr_adam,
           "lr_muon": lr_muon, "seed": seed, "switch_frac": switch_frac, "params": nparams, "curve": curve, **ev}
    json.dump(res, open(out / "result.json", "w"))
    if ck.exists():
        ck.unlink()
    print(f"  DONE {name}: val loss {ev['loss']:.4f} | head {ev['head']:.3f} mid {ev['mid']:.3f} tail {ev['tail']:.3f}",
          flush=True)
    return res


# ----------------------------------------------------------------------------- stages
SWEEP = dict(d=256, layers=4, tokens=25_000_000, adam=[1e-3, 2e-3, 4e-3], muon=[0.01, 0.02, 0.04])
MAIN = dict(widths=[128, 256, 512], layers=4, tokens=100_000_000)


def best_lrs(tag):
    rs = [json.load(open(p)) for p in RUNS.glob(f"{tag}sweep_*/result.json")]
    a = [r for r in rs if r["opt"] == "adamw"]; m_ = [r for r in rs if r["opt"] == "muon"]
    if len(a) < len(SWEEP["adam"]) or len(m_) < len(SWEEP["muon"]):
        sys.exit("LR sweep not finished - run: python lm.py sweep")
    ba = min(a, key=lambda r: r["loss"])["lr_adam"]; bm = min(m_, key=lambda r: r["loss"])["lr_muon"]
    for lst, v, grid in [("adam", ba, SWEEP["adam"]), ("muon", bm, SWEEP["muon"])]:
        if v in (grid[0], grid[-1]):
            print(f"WARNING: best {lst} LR {v} is at the edge of the sweep grid {grid}")
    return ba, bm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["download", "sweep", "main", "seeds", "lrcheck", "final", "embcheck", "report"])
    ap.add_argument("--device", default="auto"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--micro", type=int, default=None,
                    help="micro-batch (default 16); accum = 32 // micro keeps 16,384 tokens per step")
    ap.add_argument("--widths", type=int, nargs="+", default=None,
                    help="embcheck only: widths to run (default 128 256 512)")
    args = ap.parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    global RUNS
    tag = ""
    if args.synthetic:
        RUNS = ROOT / "results" / "lm_synthetic"
    if args.stage == "download":
        return make_synthetic() if args.synthetic else download()
    data_dir = make_synthetic() if args.synthetic else DATA
    if not args.synthetic and not (data_dir / FILES["train"]).exists():
        sys.exit("No data yet - run: python lm.py download")
    if args.stage == "report":
        import lm_report; return lm_report.report(RUNS)
    scale = 0.01 if args.synthetic else 1.0      # synthetic = tiny smoke test
    kw = dict(seq=128, micro=4, accum=2, eval_tokens=50_000, log_every=5, ckpt_every=10) if args.synthetic else {}
    if args.micro is not None:
        if args.micro < 1 or 32 % args.micro:
            sys.exit("--micro must divide 32")
        kw.update(micro=args.micro, accum=32 // args.micro)
    if args.stage == "sweep":
        for opt, grid in [("adamw", SWEEP["adam"]), ("muon", SWEEP["muon"])]:
            for lr in grid:
                la = lr if opt == "adamw" else 2e-3
                lm_ = lr if opt == "muon" else 0.0
                train_run(f"sweep_{opt}_lr{lr}", opt, SWEEP["d"], SWEEP["layers"], int(SWEEP["tokens"] * scale),
                          la, lm_, 0, data_dir, device, **kw)
        print("best LRs:", best_lrs(tag))
    if args.stage in ("main", "seeds"):
        ba, bm = best_lrs(tag)
        seed = 0 if args.stage == "main" else 1
        for d in MAIN["widths"]:
            for opt in ["adamw", "muon"]:
                train_run(f"main_d{d}_{opt}_s{seed}", opt, d, MAIN["layers"], int(MAIN["tokens"] * scale),
                          ba, bm if opt == "muon" else 0.0, seed, data_dir, device, **kw)
        import lm_report; lm_report.report(RUNS)
    if args.stage == "lrcheck":
        lrcheck(data_dir, device, scale, kw)
    if args.stage == "final":
        final(data_dir, device, scale, kw)
    if args.stage == "embcheck":
        embcheck(data_dir, device, scale, kw, widths=args.widths or [128, 256, 512])


# ----------------------------------------------------------------------------- LR check (reviewer: "grid edges")
LRCHECK_SWEEP = [("adamw", 3e-3), ("adamw", 8e-3), ("muon", 5e-3)]   # beyond / between the old grid edges
LRCHECK_STABILITY = [(128, 3e-3, 0), (128, 3e-3, 1)]                 # AdamW at a lower LR, both seeds, width 128


def lrcheck(data_dir, device, scale, kw):
    """A) extend the width-256 sweep past its edges; B) re-run AdamW at width 128 with LR 0.003 on both seeds
    (AdamW at 0.004 swung 0.126 in val loss between seeds there). Writes results/lm/LRCHECK.md."""
    for opt, lr in LRCHECK_SWEEP:
        train_run(f"sweep_{opt}_lr{lr}", opt, SWEEP["d"], SWEEP["layers"], int(SWEEP["tokens"] * scale),
                  lr if opt == "adamw" else 2e-3, lr if opt == "muon" else 0.0, 0, data_dir, device, **kw)
    for d, lr, seed in LRCHECK_STABILITY:
        train_run(f"lrcheck_d{d}_adamw_lr{lr}_s{seed}", "adamw", d, MAIN["layers"], int(MAIN["tokens"] * scale),
                  lr, 0.0, seed, data_dir, device, **kw)
    lrcheck_report()


def lrcheck_report():
    load = lambda p: json.load(open(p))
    sw = [load(p) for p in RUNS.glob("sweep_*/result.json")]
    lines = ["## Extended LR sweep (width 256, 25M tokens)", "| opt | lr | val loss | head | tail |", "|---|---|---|---|---|"]
    for r in sorted(sw, key=lambda r: (r["opt"], r["lr_adam"] if r["opt"] == "adamw" else r["lr_muon"])):
        lr = r["lr_adam"] if r["opt"] == "adamw" else r["lr_muon"]
        lines.append(f"| {r['opt']} | {lr} | {r['loss']:.4f} | {r['head']:.3f} | {r['tail']:.3f} |")
    for opt, key in [("adamw", "lr_adam"), ("muon", "lr_muon")]:
        rs = [r for r in sw if r["opt"] == opt]
        if rs:
            b = min(rs, key=lambda r: r["loss"]); grid = sorted(r[key] for r in rs)
            edge = " (still at the grid edge)" if b[key] in (grid[0], grid[-1]) else " (inside the grid)"
            lines.append(f"best {opt} LR: {b[key]}{edge}")
    lines += ["", "## Width 128: AdamW at LR 0.003 vs 0.004, and the rare-word penalty vs Muon",
              "| seed | AdamW lr | AdamW val | Muon val | ratio head | ratio tail | tail penalty |", "|---|---|---|---|---|---|---|"]
    for seed in (0, 1):
        mu = RUNS / f"main_d128_muon_s{seed}" / "result.json"
        cands = [(0.004, RUNS / f"main_d128_adamw_s{seed}" / "result.json"),
                 (0.003, RUNS / f"lrcheck_d128_adamw_lr0.003_s{seed}" / "result.json")]
        if not mu.exists():
            continue
        m = load(mu)
        for lr, p in cands:
            if p.exists():
                a = load(p); rh, rt = m["head"] / a["head"], m["tail"] / a["tail"]
                lines.append(f"| {seed} | {lr} | {a['loss']:.4f} | {m['loss']:.4f} | {rh:.4f} | {rt:.4f} | {rt - rh:+.4f} |")
    text = "\n".join(lines); print(text)
    (RUNS / "LRCHECK.md").write_text(text + "\n", encoding="utf-8")



# ----------------------------------------------------------------------------- final stage (pre-registered 2026-12-04)
FINAL_LR_ADAM, FINAL_LR_MUON, SWITCH_FRAC = 3e-3, 1e-2, 0.3
EMB_LR = 3e-3   # embeddings/norms AdamW LR for the control; matches the AdamW baseline


def final(data_dir, device, scale, kw):
    """A) AdamW at its new best LR (0.003) for widths 256/512, both seeds (width 128 done in lrcheck).
    B) AdamW -> Muon switch at 30% of training, every width, both seeds. Writes results/lm/FINAL.md."""
    for seed in (0, 1):
        for d in (256, 512):
            train_run(f"lrcheck_d{d}_adamw_lr{FINAL_LR_ADAM}_s{seed}", "adamw", d, MAIN["layers"],
                      int(MAIN["tokens"] * scale), FINAL_LR_ADAM, 0.0, seed, data_dir, device, **kw)
    for seed in (0, 1):
        for d in MAIN["widths"]:
            train_run(f"switch{int(SWITCH_FRAC*100)}_d{d}_s{seed}", "switch", d, MAIN["layers"],
                      int(MAIN["tokens"] * scale), FINAL_LR_ADAM, FINAL_LR_MUON, seed, data_dir, device,
                      switch_frac=SWITCH_FRAC, **kw)
    final_report()


def final_report():
    load = lambda p: json.load(open(p)) if p.exists() else None
    ratios = lambda x, a: {b: x[b] / a[b] for b in ("head", "mid", "tail", "loss")}
    L = ["# Final LM comparison (pre-registered 2026-12-04)", "",
         "## A) Muon vs the better AdamW (LR 0.003 or 0.004, whichever has lower val loss for that width and seed)",
         "| width | seed | AdamW lr | AdamW val | Muon val | r head | r mid | r tail | tail penalty |",
         "|---|---|---|---|---|---|---|---|---|"]
    pen, rtail, sw_rows = {}, {}, []
    for d in MAIN["widths"]:
        for seed in (0, 1):
            mu = load(RUNS / f"main_d{d}_muon_s{seed}" / "result.json")
            a3 = load(RUNS / f"lrcheck_d{d}_adamw_lr{FINAL_LR_ADAM}_s{seed}" / "result.json")
            a4 = load(RUNS / f"main_d{d}_adamw_s{seed}" / "result.json")
            cands = [(lr, a) for lr, a in [(0.003, a3), (0.004, a4)] if a]
            if mu and cands:
                lr, a = min(cands, key=lambda c: c[1]["loss"]); r = ratios(mu, a)
                pen.setdefault(d, []).append(r["tail"] - r["head"]); rtail.setdefault(d, []).append(r["tail"])
                L.append(f"| {d} | {seed} | {lr} | {a['loss']:.4f} | {mu['loss']:.4f} | {r['head']:.4f} | {r['mid']:.4f} | "
                         f"{r['tail']:.4f} | {r['tail'] - r['head']:+.4f} |")
            sw = load(RUNS / f"switch{int(SWITCH_FRAC*100)}_d{d}_s{seed}" / "result.json")
            if sw and a3 and mu:
                sw_rows.append((d, seed, a3, mu, sw))
    ws = [d for d in MAIN["widths"] if d in pen]
    if ws:
        full = all(len(pen[d]) == 2 for d in ws)
        mp = {d: float(np.mean(pen[d])) for d in ws}
        L += ["", "Verdicts (each seed must pass separately where stated):",
              f"- H-LM1a tail penalty > 0 at width {ws[0]} in every seed: "
              f"{'PASS' if all(p > 0 for p in pen[ws[0]]) else 'FAIL'} ({', '.join(f'{p:+.4f}' for p in pen[ws[0]])})",
              f"- H-LM1b mean penalty decreases with width: {'PASS' if all(mp[ws[i]] > mp[ws[i+1]] for i in range(len(ws)-1)) else 'FAIL'}"
              f" ({', '.join(f'{d}: {mp[d]:+.4f}' for d in ws)})",
              f"- H-LM2 Muon tail loss <= AdamW at every width: {'PASS' if all(np.mean(rtail[d]) <= 1 for d in ws) else 'FAIL'}"
              f" ({', '.join(f'{d}: {np.mean(rtail[d]):.4f}' for d in ws)})",
              "" if full and len(ws) == 3 else "[incomplete: not every width has both seeds yet]"]
    if sw_rows:
        L += ["", f"## B) AdamW -> Muon at {int(SWITCH_FRAC*100)}% vs pure AdamW (LR 0.003, same start) and pure Muon",
              "| width | seed | AdamW val | switch val | Muon val | switch: r head | r tail | penalty | Muon penalty (vs same AdamW) | share of Muon's gain kept |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        h1, h2 = [], []
        for d, seed, a, mu, sw in sw_rows:
            rs, rm = ratios(sw, a), ratios(mu, a)
            ps, pm = rs["tail"] - rs["head"], rm["tail"] - rm["head"]
            share = (a["loss"] - sw["loss"]) / (a["loss"] - mu["loss"]) if a["loss"] != mu["loss"] else float("nan")
            h1.append(ps < pm); h2.append(sw["loss"] < a["loss"])
            L.append(f"| {d} | {seed} | {a['loss']:.4f} | {sw['loss']:.4f} | {mu['loss']:.4f} | {rs['head']:.4f} | "
                     f"{rs['tail']:.4f} | {ps:+.4f} | {pm:+.4f} | {share:.2f} |")
        ok = lambda v: ("PASS" if all(v) else "FAIL") + f" ({sum(v)}/{len(v)})"
        L += ["", f"- H-SW1 switch's tail penalty < Muon's tail penalty, every width x seed: {ok(h1)}",
              f"- H-SW2 switch val loss < pure AdamW val loss, every width x seed: {ok(h2)}",
              "" if len(sw_rows) == 6 else f"[incomplete: {len(sw_rows)}/6 switch runs]"]
    text = "\n".join(L); print(text)
    (RUNS / "FINAL.md").write_text(text + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- embedding-LR control
def embcheck(data_dir, device, scale, kw, widths):
    """Muon (matrix lr FINAL_LR_MUON) with embeddings/norms on AdamW at EMB_LR (= the AdamW baseline's LR).
    Widths on the outside so the runs that decide H-EMB1 (128, 256) finish first. A CUDA OOM skips that run only.
    Writes results/lm/EMBCHECK.md. See HYPOTHESES.md, 'Embedding-LR control'."""
    for d in widths:
        for seed in (0, 1):
            name = f"embcheck_d{d}_muon_s{seed}"
            try:
                train_run(name, "muon", d, MAIN["layers"], int(MAIN["tokens"] * scale), EMB_LR, FINAL_LR_MUON,
                          seed, data_dir, device, **kw)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[OOM] {name}: {str(e).splitlines()[0]}\n      skipped; try a smaller --micro "
                      f"(the run resumes from its checkpoint if one exists)", flush=True)
                torch.cuda.empty_cache()
    embcheck_report()


def embcheck_report():
    load = lambda p: json.load(open(p)) if p.exists() else None
    ratios = lambda x, a: {b: x[b] / a[b] for b in ("head", "mid", "tail", "loss")}
    L = ["# Embedding-LR control (pre-registered in HYPOTHESES.md, 'Embedding-LR control')", "",
         f"Muon: matrix lr {FINAL_LR_MUON}, embeddings/norms AdamW lr {EMB_LR}. Baseline: pure AdamW lr {FINAL_LR_ADAM}, same width and seed.",
         "Table 1 = the old Muon run (`main_d{d}_muon_s{seed}`, embeddings/norms at 0.004) against the same AdamW baseline.", "",
         "| width | seed | AdamW val | Muon val | r_HEAD | r_MID | r_TAIL | tail penalty | Table 1 penalty | change |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    pen = {}
    for d in MAIN["widths"]:
        for seed in (0, 1):
            mu = load(RUNS / f"embcheck_d{d}_muon_s{seed}" / "result.json")
            a = load(RUNS / f"lrcheck_d{d}_adamw_lr{FINAL_LR_ADAM}_s{seed}" / "result.json")
            old = load(RUNS / f"main_d{d}_muon_s{seed}" / "result.json")
            if not mu or not a:
                L.append(f"| {d} | {seed} | {'%.4f' % a['loss'] if a else 'missing'} | "
                         f"{'missing (not run)' if not mu else '%.4f' % mu['loss']} | | | | | | |")
                continue
            r = ratios(mu, a); p = r["tail"] - r["head"]; pen[(d, seed)] = p
            if old:
                ro = ratios(old, a); p0 = ro["tail"] - ro["head"]; t1, ch = f"{p0:+.4f}", f"{p - p0:+.4f}"
            else:
                t1 = ch = "n/a"
            L.append(f"| {d} | {seed} | {a['loss']:.4f} | {mu['loss']:.4f} | {r['head']:.4f} | {r['mid']:.4f} | "
                     f"{r['tail']:.4f} | {p:+.4f} | {t1} | {ch} |")
    decisive = [(d, s) for d in (128, 256) for s in (0, 1)]
    have = [k for k in decisive if k in pen]
    L.append("")
    if len(have) < 4:
        L.append(f"[incomplete: {len(have)}/4 width 128/256 runs finished; no verdict]")
    else:
        npos = sum(pen[k] > 0 for k in decisive)
        m128 = float(np.mean([pen[(128, 0)], pen[(128, 1)]]))
        L += ["Verdicts:",
              f"- H-EMB1 tail penalty > 0 in all 4 runs (widths 128, 256): {'PASS' if npos == 4 else 'FAIL'} "
              f"({npos}/4 positive: {', '.join(f'd{d} s{s} {pen[(d, s)]:+.4f}' for d, s in decisive)})",
              f"- H-EMB2 mean tail penalty at width 128 >= +0.003: {'PASS' if m128 >= 0.003 else 'FAIL'} ({m128:+.4f})", ""]
        if npos == 4:
            L.append("Decision rule: H-EMB1 passes, so the embedding-LR mismatch does not explain the tilt at widths 128 and 256.")
        elif npos >= 2:
            L.append(f"Decision rule: {npos} of 4 positive, so the tilt is inconclusive.")
        else:
            L.append(f"Decision rule: only {npos} of 4 positive, so the tilt in Table 1 is attributed to the embedding-LR "
                     "mismatch and the paper's language-model claim is withdrawn.")
    if any(k[0] == 512 for k in pen):
        L += ["", "Width 512 is reported with no hypothesis."]
    L += ["", "Also reported, not hypotheses: r_MID and the change in penalty versus Table 1 (columns above)."]
    text = "\n".join(L); print(text)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "EMBCHECK.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
