"""Check whether the aligner's search reach limits the fast end of the simulated sweep.

    python scripts/check_aligner_reach.py
    python scripts/check_aligner_reach.py --gt data/samples/kitchen1_000000_gt.png --speeds 10 20 40 --radii 4 8

For each coarse search radius, every speed is simulated with src/synthetic.py (same seed as the
synthetic sweep) and scored with the same protocol: groups of 64, last-group reference, fixed
gain 2.7. Radius 4 is the shipped setting (reach about 22 px per axis); radius 8 reaches about
38 px. Results are printed; see docs/findings/aligner-reach.md.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import src.alignment as alignment  # noqa: E402
from src.motion_study import reconstruct_methods, score_methods  # noqa: E402
from src.synthetic import synthesize_burst  # noqa: E402


def reach_px(radius, levels=3):
    """Largest motion per axis the coarse-to-fine search can follow."""
    return radius * 2 ** (levels - 1) + sum(2 * 2 ** level for level in range(levels - 1))


def run(gt, speeds, radii, frames=1024, gain=2.7, seed=566):
    rows = []
    shipped = alignment.COARSE_SEARCH_RADIUS
    try:
        for radius in radii:
            alignment.COARSE_SEARCH_RADIUS = radius
            for speed in speeds:
                cube = synthesize_burst(gt, speed, frames, gain, seed, 0.0)
                scores = score_methods(reconstruct_methods(cube, 64, "last"), gt, gain)
                rows.append({"radius": radius, "reach_px": reach_px(radius), "speed": speed,
                             "aligned": scores["aligned"]["psnr_mean"], "taa": scores["taa"]["psnr_mean"]})
    finally:
        alignment.COARSE_SEARCH_RADIUS = shipped
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", default=os.path.join(ROOT, "data", "samples", "kitchen1_000000_gt.png"))
    parser.add_argument("--speeds", nargs="+", type=float, default=[10, 20, 40])
    parser.add_argument("--radii", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--frames", type=int, default=1024)
    args = parser.parse_args(argv)
    gt = np.asarray(Image.open(args.gt).convert("RGB"), dtype=np.float32) / 255
    rows = run(gt, args.speeds, args.radii, args.frames)
    print("| Coarse radius | Reach (px) | Speed (px) | Aligned PSNR (dB) | TAA PSNR (dB) |")
    print("|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['radius']} | {r['reach_px']} | {r['speed']:g} | {r['aligned']:.2f} | {r['taa']:.2f} |")
    return rows


if __name__ == "__main__":
    main()
