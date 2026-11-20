# DDPM in PyTorch

A readable implementation of **Denoising Diffusion Probabilistic Models** for unconditional image generation, with a CIFAR-10 recipe, a small procedural-image example, resumable sampling and FID evaluation.

## Method

The model learns to predict the Gaussian noise added to an image at a randomly sampled diffusion timestep. Generation starts from noise and applies the learned reverse process repeatedly.

```text
Training: image → sample timestep + Gaussian noise → noisy image → U-Net → noise MSE
Sampling: Gaussian noise → repeated reverse diffusion with EMA weights → generated images
Evaluation: generated images + reference images → Inception features → Fréchet distance
```

- Linear noise schedule and closed-form forward noising.
- Timestep-conditioned U-Net with residual blocks and spatial attention.
- Noise-prediction objective, Adam, warm-up, gradient clipping and exponential moving average.
- Ancestral reverse sampling with clipped reconstructed images.
- Checkpoints containing model, EMA, optimizer and RNG states.
- Sampling shards with configuration/model identity checks and atomic writes.

## Installation

Use Python 3.12. Create and activate an environment first:

```bash
python -m venv .venv
source .venv/bin/activate
```

Inside that environment, install PyTorch/torchvision using the [official installation instructions](https://pytorch.org/get-started/locally/) for your hardware, then install the remaining requirements:

```bash
pip install -r requirements.txt
```

For CPU examples, limiting `OMP_NUM_THREADS` and `MKL_NUM_THREADS` can prevent oversubscription. Large experiments need substantially more compute than the procedural example; benchmark your hardware before choosing a budget.

## Small procedural-image example

No dataset download is needed for training or sampling this example. It uses 4,096 generated 32×32 images of colored shapes rather than CIFAR-10.

```bash
python train.py --config configs/smoke.yaml --device cpu
python sample.py --expdir logs/smoke --num_samples 64 --batch_size 16 --device cpu
```

`configs/smoke.yaml` uses a smaller U-Net, 200 diffusion timesteps and 2,000 optimizer updates. These are two different counts: diffusion timesteps define the noising/denoising process; optimizer updates define the training budget. Generated grids and samples are written under `logs/smoke/`.

## CIFAR-10 workflow

The dataset is downloaded by torchvision when the CIFAR-10 loader is first used.

```bash
python train.py --config configs/cifar10_paper.yaml
python sample.py --expdir logs/cifar10_paper --num_samples 50000 --batch_size 64
python evaluate_fid.py --samples logs/cifar10_paper/samples_ema_0800000_n50000_seed0/samples.npz
```

Adjust the sampling batch size to your memory capacity **before** creating a sampling run. The paper-aligned configuration uses a 35.7M-parameter U-Net, batch 128, 1,000 diffusion timesteps and 800,000 optimizer updates. `configs/cifar10_budget.yaml` instead uses 200,000 updates and bf16 where supported; report that as a separate compute-budget experiment.

To inspect the converted authors' weights rather than train a new model:

```bash
python scripts/check_official_weights.py --num_samples 50000 --batch_size 64
python evaluate_fid.py --samples logs/official_ema_cifar10/samples_n50000/samples.npz
```

This downloads third-party model weights and can take substantial compute. A matching state-dictionary layout does not by itself establish identical outputs or benchmark performance.

## Resume and artifact integrity

Re-running an unchanged training command loads the latest completed checkpoint. Changing model/data/optimization settings requires a new experiment name; extending `total_steps` and changing logging/preview/checkpoint intervals are allowed. Checkpoints are saved before optional previews, so a failed preview does not discard an interval's completed updates. An interrupt inside an update does not publish possibly partial weights.

Training resume restores weights, optimizer, EMA and RNG states, **not the mid-epoch DataLoader cursor**. It is not a bit-for-bit continuation guarantee. Load only trusted checkpoint files: training checkpoints use Python serialization.

Sampling resumes only when model weights, configuration, device, precision, seed and shard settings match. Existing shards are checked for shape and dtype. Corrupted or unverifiable outputs require a fresh output directory; do not combine samples from different models to compute FID.

## Evaluation and reporting

The original paper reports **FID 3.17** for 50,000 generated samples compared with CIFAR-10 training data. This is a **published reference**, not a result asserted for this repository. The authors' converted checkpoint is another distinct evaluation condition.

For each experiment record the dataset/reference split, config, checkpoint identity, EMA/raw selection, number of generated images, precision, seed, hardware and measured runtime. Use the `fid_*.json` produced by `evaluate_fid.py` as the metric record. Toy-image loss or FID is not comparable to CIFAR-10 FID; a training minibatch's noise MSE is not held-out generation quality.

The repository uses pytorch-fid's TensorFlow-compatible Inception extractor and computes the Fréchet distance in `ddpm/fid.py`. FID depends on both sample count and reference data. The extractor weights may download during evaluation or integration tests.

## Tests

```bash
python -m pytest -q
```

Tests cover the noise schedule, forward/reverse diffusion identities, model structure, EMA, FID calculations, checkpoint loading, RNG isolation and small train/resume/sample/evaluation workflows. Test source is not a substitute for a recorded test run in the target environment.

## Layout

| Path | Purpose |
|---|---|
| `ddpm/` | U-Net, diffusion, EMA, data, checkpoints and FID |
| `configs/` | Procedural, CIFAR-10 and reduced-budget settings |
| `train.py` | Optimization and periodic checkpointing |
| `sample.py` | EMA/raw sampling with resumable shards |
| `evaluate_fid.py` | Reference statistics and FID |
| `scripts/check_official_weights.py` | Converted reference-weight workflow |
| `tests/` | Unit and small integration checks |

## References and attribution

- Ho, Jain & Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), NeurIPS 2020; [authors' implementation](https://github.com/hojonathanho/diffusion).
- [pesser/pytorch_diffusion](https://github.com/pesser/pytorch_diffusion), the PyTorch port referenced for U-Net module layout and converted weights.
- Heusel et al., [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500), NeurIPS 2017; [pytorch-fid](https://github.com/mseitzer/pytorch-fid).

This source package does not include datasets or pretrained weights. Their respective terms apply. Before choosing a project license or redistributing adapted third-party code, verify provenance and preserve required upstream copyright/license notices; mentioning an upstream project's license is not a replacement for its notices.

See [Third-party notices](THIRD_PARTY_NOTICES.md) for reference implementation attribution.
