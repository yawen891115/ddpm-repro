"""End-to-end checks with the toy dataset: train, resume, sample, FID (CPU, ~1-2 minutes)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TINY = ["ch=32", "ch_mult=[1,2]", "num_res_blocks=1", "timesteps=20", "batch_size=8",
        "num_vis_samples=4", "sample_every=10", "log_every=5"]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_train_resume_sample_and_fid(tmp_path):
    logdir = tmp_path / "logs"
    base = ["train.py", "--config", "configs/smoke.yaml", "--device", "cpu", "--set",
            f"logdir={logdir}", *TINY, "save_every=10"]
    run(*base, "total_steps=10")
    run(*base, "total_steps=20")                       # same command, larger budget: resumes
    expdir = logdir / "smoke"
    ckpts = sorted((expdir / "checkpoints").glob("step_*.pt"))
    assert ckpts[-1].name == "step_0000020.pt"
    assert (expdir / "samples" / "ema_0000020.png").exists()

    run("sample.py", "--expdir", expdir, "--num_samples", "12", "--batch_size", "5",
        "--device", "cpu")
    sample_dirs = list(expdir.glob("samples_ema_0000020_n12_seed0"))
    assert sample_dirs, "sample folder missing"
    images = np.load(sample_dirs[0] / "samples.npz")["images"]
    assert images.shape == (12, 32, 32, 3) and images.dtype == np.uint8
    assert len(list(sample_dirs[0].glob("shard_*.npz"))) == 3      # 5 + 5 + 2

    ref = tmp_path / "ref.npz"
    rng = np.random.default_rng(0)
    np.savez(ref, images=rng.integers(0, 256, (12, 32, 32, 3), dtype=np.uint8))
    run("evaluate_fid.py", "--samples", sample_dirs[0] / "samples.npz", "--ref", ref,
        "--device", "cpu", "--batch_size", "6")
    out = json.loads(next(sample_dirs[0].glob("fid_*.json")).read_text())
    assert np.isfinite(out["fid"]) and out["num_samples"] == 12


def test_checkpoint_holds_model_ema_and_optimizer(tmp_path):
    run("train.py", "--config", "configs/smoke.yaml", "--device", "cpu", "--set",
        f"logdir={tmp_path}", *TINY, "total_steps=3", "save_every=3", "sample_every=1000")
    ckpt = torch.load(tmp_path / "smoke" / "checkpoints" / "step_0000003.pt", weights_only=False)
    assert set(ckpt) >= {"step", "model", "ema", "optimizer", "rng"}
    assert ckpt["step"] == 3
    # The EMA weights move slowly: after 3 steps they differ from the raw weights.
    diffs = [(ckpt["model"][k].float() - ckpt["ema"][k].float()).abs().max().item()
             for k in ckpt["model"] if ckpt["model"][k].dtype.is_floating_point]
    assert max(diffs) > 0
