"""Train DDPM (Algorithm 1 of the paper).

    python train.py --config configs/cifar10_paper.yaml
    python train.py --config configs/cifar10_paper.yaml --set amp=bf16   # optional bfloat16 autocast

Re-running the same command resumes from the newest checkpoint in logs/<expname>/checkpoints.
Watch progress with:  tensorboard --logdir logs
"""

from __future__ import annotations

import argparse
import time

import imageio.v2 as imageio
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ddpm.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from ddpm.config import load_config, save_config
from ddpm.data import infinite_loader, load_train_images
from ddpm.ema import EMA
from ddpm.fid import to_uint8
from ddpm.utils import (amp_context, build_diffusion, build_model, image_grid, pick_device,
                        rng_devices, seed_everything)


def learning_rate(cfg, step: int) -> float:
    """Linear warm-up to cfg.lr over cfg.warmup steps, then constant (official code)."""
    return cfg.lr * min(step / cfg.warmup, 1.0) if cfg.warmup > 0 else cfg.lr


@torch.no_grad()
def save_sample_grid(cfg, diffusion, ema_model, device, path) -> None:
    """Sample a grid with the EMA weights from the same noise every time (comparable grids).
    fork_rng saves and restores the CPU *and* GPU random states, so training randomness
    (noise, timesteps, dropout) continues exactly as if no grid had been drawn."""
    with torch.random.fork_rng(devices=rng_devices(device)):
        torch.manual_seed(1234)
        x = diffusion.sample(ema_model, (cfg.num_vis_samples, 3, cfg.image_size, cfg.image_size),
                             device, cfg.clip_denoised)
    imageio.imwrite(path, image_grid(to_uint8(x)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    if min(cfg.total_steps, cfg.log_every, cfg.sample_every, cfg.save_every, cfg.keep_ckpts) < 1:
        raise ValueError("Step counts, logging intervals and checkpoint retention must be positive")
    device = pick_device(args.device)
    seed_everything(cfg.seed)
    expdir, ckpt_dir = cfg.expdir, cfg.expdir / "checkpoints"
    last = latest_checkpoint(ckpt_dir)
    if last is not None:
        previous = load_config(str(expdir / "config.yaml"))
        allowed = {"total_steps", "log_every", "sample_every", "num_vis_samples",
                   "save_every", "keep_ckpts"}
        changed = [key for key, value in vars(cfg).items()
                   if key not in allowed and getattr(previous, key) != value]
        if changed:
            raise ValueError(f"Resume settings changed: {changed}; use a new expname")
    (expdir / "samples").mkdir(parents=True, exist_ok=True)
    print(f"device={device}  experiment dir={expdir}")

    images = load_train_images(cfg)
    batches = infinite_loader(images, cfg.batch_size, cfg.random_flip,
                              cfg.num_workers if device.type == "cuda" else 0)
    print(f"training images: {len(images)}")

    model = build_model(cfg).to(device)
    ema = EMA(model, cfg.ema_decay)
    diffusion = build_diffusion(cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)   # TF defaults: (0.9, 0.999), 1e-8
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    start = 0
    last = latest_checkpoint(ckpt_dir)
    if last is not None:
        start = load_checkpoint(last, model, ema, optimizer)
        print(f"resumed from {last.name} (step {start})")

    if cfg.total_steps < start:
        raise ValueError("total_steps cannot be below the resumed checkpoint step")
    save_config(cfg, expdir / "config.yaml")
    autocast = amp_context(cfg.amp, device)
    writer = SummaryWriter(str(expdir / "tensorboard"))
    step = start
    t0 = time.time()
    pbar = tqdm(range(start + 1, cfg.total_steps + 1), initial=start, total=cfg.total_steps,
                dynamic_ncols=True)
    try:
        for step in pbar:
            model.train()
            x0 = next(batches).to(device, non_blocking=True)
            with autocast():
                loss = diffusion.training_loss(model, x0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            lr = learning_rate(cfg, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            ema.update(model)

            if step % cfg.log_every == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/grad_norm", float(grad_norm), step)
                writer.add_scalar("train/lr", lr, step)
                writer.add_scalar("train/iters_per_sec", cfg.log_every / (time.time() - t0), step)
                t0 = time.time()
            if step % cfg.save_every == 0 or step == cfg.total_steps:
                save_checkpoint(ckpt_dir, step, model, ema, optimizer, cfg.keep_ckpts)
            if step % cfg.sample_every == 0:
                save_sample_grid(cfg, diffusion, ema.model, device,
                                 expdir / "samples" / f"ema_{step:07d}.png")
    except KeyboardInterrupt:
        print("\ninterrupted: resume from the last complete atomic checkpoint")
        raise
    finally:
        writer.close()
    print(f"done. Next: python sample.py --expdir {expdir} --num_samples 50000")


if __name__ == "__main__":
    main()
