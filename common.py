"""Shared helpers: device selection, seeded generators, JSON I/O, skip-if-done."""
import json, os, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(pref)
    if dev.type == "cuda" and not torch.cuda.is_available():
        sys.exit("ERROR: --device cuda requested but CUDA is not available. Run: python check_env.py")
    return dev


def make_gen(device, seed: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def add_common_args(ap):
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test version")
    ap.add_argument("--force", action="store_true", help="re-run even if output exists")
    return ap


def out_path(name: str, quick: bool) -> Path:
    RESULTS.mkdir(exist_ok=True)
    return RESULTS / (f"quick_{name}" if quick else name)


def fig_path(name: str, quick: bool) -> Path:
    FIGS.mkdir(exist_ok=True)
    return FIGS / (f"quick_{name}" if quick else name)


def already_done(path: Path, force: bool) -> bool:
    if path.exists() and not force:
        print(f"[skip] {path.name} exists (use --force to re-run)")
        return True
    return False


def save_json(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written result


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def banner(name: str, device):
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "-"
    print(f"=== {name} | device={device} ({gpu}) | torch {torch.__version__} | {time.strftime('%H:%M:%S')}",
          flush=True)
