"""Compute FID between generated samples and a reference set.

    python evaluate_fid.py --samples logs/cifar10_paper/samples_ema_.../samples.npz
    python evaluate_fid.py --samples ... --ref cifar10-test       # paper also reports 5.24 vs test

--ref can be cifar10-train (default, the paper's protocol), cifar10-test, a .npz of uint8
images (key "images"), or a .npz of precomputed statistics (keys "mu" and "sigma").
Reference statistics are cached in stats/ so they are computed only once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ddpm.data import cifar10_uint8
from ddpm.fid import InceptionFeatures, feature_stats, frechet_distance
from ddpm.utils import pick_device


def reference_stats(ref: str, datadir: str, extractor: InceptionFeatures):
    if ref in ("cifar10-train", "cifar10-test"):
        cache = Path("stats") / f"{ref.replace('-', '_')}.npz"
        if not cache.exists():
            print(f"computing Inception statistics of {ref} (once) ...")
            imgs = cifar10_uint8(datadir, train=(ref == "cifar10-train"))
            mu, sigma = feature_stats(extractor(imgs))
            cache.parent.mkdir(exist_ok=True)
            np.savez(cache, mu=mu, sigma=sigma, num_images=len(imgs))
        data = np.load(cache)
        return data["mu"], data["sigma"]
    data = np.load(ref)
    if "mu" in data:
        return data["mu"], data["sigma"]
    return feature_stats(extractor(data["images"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, help="samples.npz written by sample.py")
    parser.add_argument("--ref", default="cifar10-train")
    parser.add_argument("--datadir", default="data")
    parser.add_argument("--num", type=int, default=None, help="use only the first N samples")
    parser.add_argument("--batch_size", type=int, default=250)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    extractor = InceptionFeatures(pick_device(args.device), args.batch_size)
    samples = np.load(args.samples)["images"][: args.num]
    mu_s, sigma_s = feature_stats(extractor(samples))
    mu_r, sigma_r = reference_stats(args.ref, args.datadir, extractor)
    fid = frechet_distance(mu_s, sigma_s, mu_r, sigma_r)

    result = {"fid": fid, "num_samples": int(len(samples)), "reference": args.ref,
              "inception": "pytorch-fid pt_inception-2015-12-05 (pool3, 2048-d)"}
    out = Path(args.samples).with_name(f"fid_{args.ref.replace('/', '_')}_n{len(samples)}.json")
    out.write_text(json.dumps(result, indent=2))
    print(f"FID = {fid:.3f}  ({len(samples)} samples vs {args.ref}); saved {out}")


if __name__ == "__main__":
    main()
