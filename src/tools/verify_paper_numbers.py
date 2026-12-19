#!/usr/bin/env python3
"""Recompute the paper's N3V rate/quality comparison (Table 1) from the released models.

Usage:  python tools/verify_paper_numbers.py <hf_repo_dir>

<hf_repo_dir> is a local copy of the Hugging Face repository with
  models/n3v/<scene>/lev<L>/{bitstream/, mean_metrics.json}
  baselines/rd4dgs_retrained/n3v/<scene>/lev<L>/{bitstream/, mean_metrics.json}

Size = sum of all files in bitstream/, MB = bytes / 1024**2 (as in the paper).
Savings = 1 - size_ours / size_base. Averages are over scenes per level, and the overall
average is the mean over all (scene, level) pairs.
"""
import json
import os
import sys

N3V = ["coffee_martini", "cook_spinach", "cut_roasted_beef", "flame_salmon_1", "flame_steak", "sear_steak"]
LEVELS = [1, 2, 4, 6]


def size_mb(d):
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1024**2


def load(root, ds, scene, lev):
    d = os.path.join(root, ds, scene, f"lev{lev}")
    m = json.load(open(os.path.join(d, "mean_metrics.json")))
    return size_mb(os.path.join(d, "bitstream")), m["PSNR"], m["SSIM"], m["LPIPS"]


def table(hf, ds, scenes):
    ours_root = os.path.join(hf, "models")
    base_root = os.path.join(hf, "baselines", "rd4dgs_retrained")
    print(f"\n{ds}: scenes = {', '.join(scenes)}")
    print(f"{'lev':>4} {'base MB':>8} {'ours MB':>8} {'save %':>7} {'dPSNR':>7} {'dSSIM':>8} {'dLPIPS':>8}")
    all_save, all_dp = [], []
    for lev in LEVELS:
        b = [load(base_root, ds, s, lev) for s in scenes]
        o = [load(ours_root, ds, s, lev) for s in scenes]
        mean = lambda xs, i: sum(x[i] for x in xs) / len(xs)
        all_save += [1 - oo[0] / bb[0] for oo, bb in zip(o, b)]
        all_dp += [oo[1] - bb[1] for oo, bb in zip(o, b)]
        print(f"{lev:>4} {mean(b, 0):8.2f} {mean(o, 0):8.2f} {100 * (1 - mean(o, 0) / mean(b, 0)):7.1f} "
              f"{mean(o, 1) - mean(b, 1):+7.2f} {mean(o, 2) - mean(b, 2):+8.4f} {mean(o, 3) - mean(b, 3):+8.4f}")
    print(f"mean over all runs: saving {100 * sum(all_save) / len(all_save):.1f}% "
          f"(range {100 * min(all_save):.1f}-{100 * max(all_save):.1f}%), dPSNR {sum(all_dp) / len(all_dp):+.2f} dB")


if __name__ == "__main__":
    hf = sys.argv[1] if len(sys.argv) > 1 else "."
    table(hf, "n3v", N3V)
