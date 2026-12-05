# DDPM in PyTorch

An implementation of [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) for unconditional
image generation: linear noise schedule, a timestep-conditioned U-Net with attention, the noise-prediction loss with
EMA weights, ancestral sampling, resumable checkpoints and sampling shards, and FID evaluation with the
TensorFlow-compatible Inception network from pytorch-fid.

*Written in 2026 from the paper; the repository records no training run or benchmark numbers.*

## Quick start (CPU, nothing to download)

```bash
pip install -r requirements.txt        # install torch/torchvision for your hardware first
python train.py --config configs/smoke.yaml --device cpu
python sample.py --expdir logs/smoke --num_samples 64 --batch_size 16 --device cpu
```

This trains a small U-Net for 2,000 updates on 4,096 generated 32×32 images of colored shapes. Samples and grids are
written to `logs/smoke/`.

## CIFAR-10

```bash
python train.py --config configs/cifar10_paper.yaml     # 35.7M-parameter U-Net, batch 128, 1,000 steps, 800k updates
python sample.py --expdir logs/cifar10_paper --num_samples 50000 --batch_size 64
python evaluate_fid.py --samples logs/cifar10_paper/samples_ema_0800000_n50000_seed0/samples.npz
```

`configs/cifar10_budget.yaml` is a separate 200k-update, bf16 setting. `scripts/check_official_weights.py` samples from
the authors' converted weights (a third-party download) for comparison. Re-running a training command resumes from
the latest checkpoint (weights, optimizer, EMA and RNG, not the DataLoader position); load only checkpoints you trust.

## Results

This repository records no CIFAR-10 run. The paper reports FID 3.17 for 50,000 samples against the training set; that is
a published reference, not a measurement of this code. Each `evaluate_fid.py` run writes `fid_*.json` with the sample
count, reference split, checkpoint, precision and seed. `python -m pytest -q` runs 21 tests (about a minute on CPU) covering the
noise schedule, forward and reverse identities, U-Net, EMA, FID, checkpointing and a small train, resume, sample and evaluate cycle.

## Layout

| Path | Contents |
|---|---|
| `ddpm/` | U-Net, diffusion, EMA, data, checkpoints, FID |
| `train.py`, `sample.py`, `evaluate_fid.py` | Entry points |
| `configs/`, `scripts/`, `tests/` | Settings, official-weights check, tests |

U-Net layout and converted weights follow [pesser/pytorch_diffusion](https://github.com/pesser/pytorch_diffusion);
FID follows [pytorch-fid](https://github.com/mseitzer/pytorch-fid). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
