#!/usr/bin/env python3
"""
Run the trained CSI activity classifier (cnn_data/model_best.pt) on a new
CSI CSV recorded with sync_collect.py.

Reuses the exact same preprocessing pipeline (calibration, outlier
rejection, resampling, smoothing, edge trimming, windowing) that
preprocess_csi_cnn.py used to build the training set -- the settings are
read back out of the checkpoint itself, so you never have to remember or
re-type --window-sec / --target-hz / etc. by hand.

Usage:
    # Classify every window in a new recording:
    python3 predict_csi_cnn.py --model cnn_data/model_best.pt --csi-csv new_recording_csi.csv

Requires:
    pip install torch numpy scipy pandas
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Ensure script can find modules in current directory and ./data/
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.extend([str(SCRIPT_DIR), str(SCRIPT_DIR / "data")])

# Fallback import for preprocesses vs preprocess_csi_cnn
try:
    from preprocess_csi_cnn import (
        load_csi_csv, calibrate_phase, outlier_mask, resample_uniform, ema_smooth, make_windows,
    )
except ModuleNotFoundError:
    from preprocesses import (
        load_csi_csv, calibrate_phase, outlier_mask, resample_uniform, ema_smooth, make_windows,
    )

from train_csi_cnn import CSI1DCNN


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = CSI1DCNN(ckpt["in_channels"], ckpt["n_classes"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def build_windows_from_csv(csv_path, meta):
    """Same pipeline as preprocess_csi_cnn.process_file(), but for one
    unlabeled file -- returns windows (unnormalized) + their start times."""
    t_rel, amp, phase = load_csi_csv(csv_path)

    calibrated = calibrate_phase(phase)
    mask = outlier_mask(calibrated, thresh=meta["outlier_thresh"])
    t_rel, amp, calibrated = t_rel[mask], amp[mask], calibrated[mask]
    if len(t_rel) < 5:
        raise RuntimeError(f"too few packets left after filtering ({len(t_rel)})")

    target_hz = meta["target_hz"]
    new_t, amp_grid = resample_uniform(t_rel, amp, target_hz)
    _, phase_grid = resample_uniform(t_rel, calibrated, target_hz)

    amp_grid = ema_smooth(amp_grid, meta["ema_alpha"])
    phase_grid = ema_smooth(phase_grid, meta["ema_alpha"])

    te = meta["trim_edges"]
    n_sub = amp_grid.shape[1]
    if te > 0 and n_sub - 2 * te > 1:
        amp_grid = amp_grid[:, te:n_sub - te]
        phase_grid = phase_grid[:, te:n_sub - te]

    window_samples = max(1, int(round(meta["window_sec"] * target_hz)))
    stride_samples = max(1, int(round(meta["stride_sec"] * target_hz)))
    X = make_windows(amp_grid, phase_grid, window_samples, stride_samples)

    window_start_times = new_t[0::stride_samples][: len(X)]
    return X, window_start_times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn_data/model_best.pt")
    ap.add_argument("--csi-csv", required=True, help="New CSI recording to classify")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.model, device)
    meta = ckpt["preprocessing_meta"]
    class_names = ckpt["class_names"]
    mean = torch.from_numpy(ckpt["channel_mean"]).float()
    std = torch.from_numpy(ckpt["channel_std"]).float()

    print(f"[model] {args.model}  test_acc={ckpt['test_acc']:.3f}  classes={class_names}")
    print(f"[preprocessing] window={meta['window_sec']}s stride={meta['stride_sec']}s "
          f"target_hz={meta['target_hz']} trim_edges={meta['trim_edges']}")

    X, window_start_times = build_windows_from_csv(args.csi_csv, meta)
    if len(X) == 0:
        raise SystemExit("[error] recording too short to produce a single window")
    print(f"[data] {len(X)} windows extracted from {args.csi_csv}")

    X_t = torch.from_numpy(X).float()
    X_t = (X_t - mean) / std  # same per-channel normalization used at training time

    all_probs = []
    with torch.no_grad():
        for i in range(0, len(X_t), args.batch_size):
            batch = X_t[i:i + args.batch_size].to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    all_probs = np.concatenate(all_probs, axis=0)
    preds = all_probs.argmax(axis=1)

    print("\nt_start(s)   prediction   probabilities")
    for t, p, probs in zip(window_start_times, preds, all_probs):
        prob_str = "  ".join(f"{n}={pv:.2f}" for n, pv in zip(class_names, probs))
        print(f"{t:8.2f}     {class_names[p]:<10}  {prob_str}")

    counts = np.bincount(preds, minlength=len(class_names))
    majority = class_names[int(np.argmax(counts))]
    print("\n[summary]")
    for name, c in zip(class_names, counts):
        print(f"  {name}: {c}/{len(preds)} windows ({100*c/len(preds):.1f}%)")
    print(f"  majority vote for this recording: {majority}")


if __name__ == "__main__":
    main()