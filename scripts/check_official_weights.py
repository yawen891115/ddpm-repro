"""Sanity-check the sampler and the FID code with the authors' own CIFAR-10 model.

The official TensorFlow EMA weights (step 790k) were converted to PyTorch by
github.com/pesser/pytorch_diffusion (MIT licence). Our U-Net uses the same module names,
so the expected state dictionary can be loaded strictly. Evaluate the generated
samples separately; matching keys does not establish numerical equivalence or
paper-level performance. Sample counts and evaluation protocols affect FID.

    python scripts/check_official_weights.py --num_samples 50000
    python scripts/check_official_weights.py --num_samples 10000

If the download link no longer works, download the file by hand and pass --ckpt PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpm.config import load_config                     # noqa: E402
from ddpm.utils import build_model, pick_device         # noqa: E402
from sample import generate                             # noqa: E402

URL = "https://heibox.uni-heidelberg.de/f/2e4f01e2d9ee49bab1d5/?dl=1"   # ema_cifar10, step 790k
MD5 = "1fa350b952534ae442b1d5235cce5cd3"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default="checkpoints/official_ema_cifar10_790k.ckpt")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=1000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    path = Path(args.ckpt)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading the converted official weights to {path} ...")
        tmp = path.with_suffix(".part")
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request) as response, open(tmp, "wb") as f:
            shutil.copyfileobj(response, f)
        tmp.replace(path)                       # only a finished download gets the real name
    if md5(path) != MD5:
        raise SystemExit(f"checksum mismatch for {path}; delete it and download again")

    cfg = load_config("configs/cifar10_paper.yaml")
    device = pick_device(args.device)
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))   # strict: names must match
    print("official weights loaded into our U-Net (all keys matched)")

    outdir = Path("logs/official_ema_cifar10") / f"samples_n{args.num_samples}"
    generate(cfg, model, outdir, args.num_samples, args.batch_size, device)
    print(f"done. Next: python evaluate_fid.py --samples {outdir / 'samples.npz'}")


if __name__ == "__main__":
    main()
