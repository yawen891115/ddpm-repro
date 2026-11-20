"""Generate samples with the EMA weights (Algorithm 2) and save them for FID.

    python sample.py --expdir logs/cifar10_paper --num_samples 50000 --batch_size 1000

Samples are written in shards (shard_00000.npz, ...) and the run can be restarted: shards
that already exist are skipped. When all shards exist they are merged into samples.npz
(uint8, N x 32 x 32 x 3) and a 10x10 preview grid.png is saved next to it.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import dataclasses
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from ddpm.checkpoint import latest_checkpoint, load_checkpoint
from ddpm.config import load_config
from ddpm.ema import EMA
from ddpm.fid import to_uint8
from ddpm.utils import amp_context, build_diffusion, build_model, image_grid, pick_device


def generate(cfg, model, outdir: Path, num_samples: int, batch_size: int, device,
             seed: int = 0, amp: str = "none") -> np.ndarray:
    if num_samples <= 0 or batch_size <= 0:
        raise ValueError("num_samples and batch_size must be positive")
    diffusion = build_diffusion(cfg, device)
    autocast = amp_context(amp, torch.device(device))
    outdir.mkdir(parents=True, exist_ok=True)
    # Shards from an earlier run are reused, so the settings that decide their content
    # must not change between runs.
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    meta = {"num_samples": num_samples, "batch_size": batch_size, "seed": seed,
            "model_sha256": digest.hexdigest(), "config": dataclasses.asdict(cfg),
            "amp": amp, "device": str(device), "torch": torch.__version__}
    meta = json.loads(json.dumps(meta))
    meta_path = outdir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old != meta:
            raise SystemExit(f"{outdir} was started with {old}, now {meta}. Use the same "
                             "settings to resume, or delete that folder to start over.")
    else:
        if list(outdir.glob("shard_*.npz")):
            raise ValueError("Existing shards have no verifiable metadata; use a new directory")
        temp_meta = meta_path.with_suffix(".tmp")
        temp_meta.write_text(json.dumps(meta, sort_keys=True))
        temp_meta.replace(meta_path)
    n_shards = (num_samples + batch_size - 1) // batch_size
    for k in range(n_shards):
        shard = outdir / f"shard_{k:05d}.npz"
        n = min(batch_size, num_samples - k * batch_size)
        if shard.exists():
            with np.load(shard, allow_pickle=False) as saved:
                images = saved["images"]
                if images.shape != (n, cfg.image_size, cfg.image_size, 3) or images.dtype != np.uint8:
                    raise ValueError(f"Invalid existing shard: {shard}")
            continue
        torch.manual_seed(seed * 1_000_003 + k)        # every shard has its own fixed noise
        t0 = time.time()
        with autocast():   # bf16 only speeds up the network; the diffusion maths stays fp32
            x = diffusion.sample(model, (n, 3, cfg.image_size, cfg.image_size), device,
                                 cfg.clip_denoised, progress=True)
        temporary = shard.with_suffix(".tmp")
        with open(temporary, "wb") as stream:
            np.savez(stream, images=to_uint8(x))
        temporary.replace(shard)
        print(f"shard {k + 1}/{n_shards}: {n} images in {time.time() - t0:.0f}s")

    images = np.concatenate([np.load(outdir / f"shard_{k:05d}.npz", allow_pickle=False)["images"]
                             for k in range(n_shards)])[:num_samples]
    np.savez(outdir / "samples.npz", images=images)
    imageio.imwrite(outdir / "grid.png", image_grid(images[:100], ncol=10))
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expdir", required=True)
    parser.add_argument("--ckpt", default=None, help="checkpoint file (default: newest)")
    parser.add_argument("--num_samples", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=1000)
    parser.add_argument("--raw", action="store_true", help="use raw weights instead of EMA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", default="none", choices=["none", "bf16"],
                        help="bf16 autocast for the U-Net (faster on Ampere/Ada GPUs)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    expdir = Path(args.expdir)
    cfg = load_config(str(expdir / "config.yaml"))
    device = pick_device(args.device)
    model = build_model(cfg).to(device)
    ema = EMA(model, cfg.ema_decay)
    ckpt = Path(args.ckpt) if args.ckpt else latest_checkpoint(expdir / "checkpoints")
    if ckpt is None:
        raise SystemExit(f"no checkpoint in {expdir / 'checkpoints'}")
    step = load_checkpoint(ckpt, model, ema, restore_rng=False)
    net = (model if args.raw else ema.model).eval()

    tag = "raw" if args.raw else "ema"
    outdir = expdir / f"samples_{tag}_{step:07d}_n{args.num_samples}_seed{args.seed}"
    print(f"sampling {args.num_samples} images from step {step} ({tag} weights) -> {outdir}")
    generate(cfg, net, outdir, args.num_samples, args.batch_size, device, args.seed, args.amp)
    print(f"done. Next: python evaluate_fid.py --samples {outdir / 'samples.npz'}")


if __name__ == "__main__":
    main()
