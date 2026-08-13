#!/usr/bin/env python3
"""
Turn the raw CSI CSVs (empty_csi.csv / standing_csi.csv / walking_csi.csv,
produced by sync_collect.py) into fixed-size windows a 1D CNN can train on.

Pipeline per file (same calibration ideas as your real-time plotter, just
applied offline over the whole recording instead of one live window):

 1. Parse amplitude_json / phase_json back into arrays, keep only rows
    whose subcarrier count matches the file's dominant length.
 2. Per-packet phase calibration: unwrap across subcarriers, then remove
    the linear (slope+intercept) trend -- each packet has its own random
    sampling-time-offset slope, so this MUST happen before anything else
    touches phase.
 3. MAD-based outlier-packet rejection over the whole recording (drops
    glitched packets before they can corrupt a window).
 4. Resample amplitude + calibrated phase from irregular packet arrival
    times onto a uniform time grid (--target-hz), since CSI arrives at a
    data-dependent rate but a CNN wants fixed-length, evenly-spaced input.
 5. Light causal EMA smoothing along time (per subcarrier) to knock down
    residual jitter.
 6. Trim noisy edge subcarriers.
 7. Slide a fixed-duration window (--window-sec, stride --stride-sec)
    over the uniform grid. Each window -> one CNN sample of shape
    (window_samples, 2 * n_subcarriers_kept), amplitude and calibrated
    phase concatenated along the channel axis.
 8. Split each class's windows into train/val/test by TIME (first 70%,
    next 15%, last 15%) -- never randomly -- so overlapping windows from
    the same moment never leak across splits.
 9. z-score normalize every channel using train-set statistics only.
10. Save train/val/test/meta to one .npz + a small metadata.json.

Pose CSVs are not used here: for this 3-class task the label already comes
from which file a packet is in, so pose ground truth isn't needed to train
the classifier. (If you later want a pose-regression or multimodal model,
the same resample_uniform() step can be reused on the pose CSVs against
the same time grid.)

Usage:
    python3 preprocess_csi_cnn.py \
        --empty-csi empty_csi.csv --standing-csi standing_csi.csv --walking-csi walking_csi.csv \
        --out-dir ./cnn_data --window-sec 1.0 --stride-sec 0.5 --target-hz 100

Requires:
    pip install numpy pandas scipy
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.signal import lfilter


# ============================================================================
# Step 1 -- load + filter
# ============================================================================
def load_csi_csv(path):
    df = pd.read_csv(path)
    df = df.sort_values("t_rel").reset_index(drop=True)

    amp_list = df["amplitude_json"].apply(json.loads).tolist()
    phase_list = df["phase_json"].apply(json.loads).tolist()
    lengths = [len(a) for a in amp_list]
    target_len = max(set(lengths), key=lengths.count)

    keep_idx = [i for i, L in enumerate(lengths) if L == target_len]
    dropped = len(lengths) - len(keep_idx)
    if dropped:
        print(f"  [{os.path.basename(path)}] dropped {dropped}/{len(lengths)} rows "
              f"with off-mode subcarrier count (kept length={target_len})")

    amp = np.array([amp_list[i] for i in keep_idx], dtype=np.float64)
    phase = np.array([phase_list[i] for i in keep_idx], dtype=np.float64)
    t_rel = df["t_rel"].to_numpy()[keep_idx]
    t_rel = t_rel - t_rel[0]  # start each recording at t=0
    return t_rel, amp, phase


# ============================================================================
# Step 2 -- per-packet phase calibration (vectorized unwrap + detrend)
# ============================================================================
def calibrate_phase(phase_2d):
    unwrapped = np.unwrap(phase_2d, axis=1)
    n_sub = unwrapped.shape[1]
    x = np.arange(n_sub)
    xmean = x.mean()
    xvar = np.sum((x - xmean) ** 2)
    ymean = unwrapped.mean(axis=1, keepdims=True)
    slope = np.sum((x - xmean) * (unwrapped - ymean), axis=1, keepdims=True) / xvar
    intercept = ymean - slope * xmean
    fitted = slope * x + intercept
    return unwrapped - fitted


# ============================================================================
# Step 3 -- MAD-based outlier packet rejection
# ============================================================================
def outlier_mask(calibrated_phase, thresh=3.5):
    n = calibrated_phase.shape[0]
    if n < 5:
        return np.ones(n, dtype=bool)
    median_vec = np.median(calibrated_phase, axis=0)
    deviations = np.mean(np.abs(calibrated_phase - median_vec), axis=1)
    med_dev = np.median(deviations)
    mad = np.median(np.abs(deviations - med_dev)) + 1e-9
    robust_z = 0.6745 * (deviations - med_dev) / mad
    keep = np.abs(robust_z) < thresh
    if keep.sum() == 0:
        return np.ones(n, dtype=bool)
    return keep


# ============================================================================
# Step 4 -- resample onto a uniform time grid
# ============================================================================
def resample_uniform(t, arr2d, target_hz):
    new_t = np.arange(t[0], t[-1], 1.0 / target_hz)
    out = np.empty((len(new_t), arr2d.shape[1]), dtype=np.float64)
    for j in range(arr2d.shape[1]):
        out[:, j] = np.interp(new_t, t, arr2d[:, j])
    return new_t, out


# ============================================================================
# Step 5 -- causal EMA smoothing along time, per subcarrier
# ============================================================================
def ema_smooth(arr2d, alpha):
    if alpha >= 1.0:
        return arr2d
    b = [alpha]
    a = [1.0, -(1.0 - alpha)]
    return lfilter(b, a, arr2d, axis=0)


# ============================================================================
# Step 7 -- windowing
# ============================================================================
def make_windows(amp, phase, window_samples, stride_samples):
    n = amp.shape[0]
    segments = []
    for start in range(0, n - window_samples + 1, stride_samples):
        seg = np.concatenate(
            [amp[start:start + window_samples], phase[start:start + window_samples]],
            axis=1,
        )
        segments.append(seg)
    if not segments:
        return np.empty((0, window_samples, amp.shape[1] * 2))
    return np.stack(segments)


# ============================================================================
# Step 8 -- time-ordered split (never random -- windows overlap in time)
# ============================================================================
def split_windows(X, train_frac=0.70, val_frac=0.15):
    n = len(X)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return X[:n_train], X[n_train:n_train + n_val], X[n_train + n_val:]


# ============================================================================
# Per-file pipeline
# ============================================================================
def process_file(path, label, args):
    print(f"[{label}] loading {path}")
    t_rel, amp, phase = load_csi_csv(path)
    print(f"  packets kept: {len(t_rel)}  span: {t_rel[-1]:.1f}s")

    calibrated = calibrate_phase(phase)
    mask = outlier_mask(calibrated, thresh=args.outlier_thresh)
    n_dropped = (~mask).sum()
    if n_dropped:
        print(f"  outlier rejection dropped {n_dropped}/{len(mask)} packets")
    t_rel, amp, calibrated = t_rel[mask], amp[mask], calibrated[mask]

    if len(t_rel) < 5:
        raise RuntimeError(f"[{label}] too few packets left after filtering ({len(t_rel)})")

    new_t, amp_grid = resample_uniform(t_rel, amp, args.target_hz)
    _, phase_grid = resample_uniform(t_rel, calibrated, args.target_hz)
    print(f"  resampled to {args.target_hz} Hz -> {len(new_t)} samples ({new_t[-1]:.1f}s)")

    amp_grid = ema_smooth(amp_grid, args.ema_alpha)
    phase_grid = ema_smooth(phase_grid, args.ema_alpha)

    te = args.trim_edges
    n_sub = amp_grid.shape[1]
    if te > 0 and n_sub - 2 * te > 1:
        amp_grid = amp_grid[:, te:n_sub - te]
        phase_grid = phase_grid[:, te:n_sub - te]

    window_samples = max(1, int(round(args.window_sec * args.target_hz)))
    stride_samples = max(1, int(round(args.stride_sec * args.target_hz)))
    X = make_windows(amp_grid, phase_grid, window_samples, stride_samples)
    print(f"  windows: {len(X)}  shape per window: {X.shape[1:] if len(X) else '(none)'}")
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--empty-csi", required=True)
    ap.add_argument("--standing-csi", required=True)
    ap.add_argument("--walking-csi", required=True)
    ap.add_argument("--out-dir", default="./cnn_data")
    ap.add_argument("--window-sec", type=float, default=1.0, help="Window duration (seconds)")
    ap.add_argument("--stride-sec", type=float, default=0.5, help="Window stride (seconds)")
    ap.add_argument("--target-hz", type=float, default=100.0, help="Uniform resample rate")
    ap.add_argument("--trim-edges", type=int, default=2, help="Subcarriers to drop from each end")
    ap.add_argument("--outlier-thresh", type=float, default=3.5, help="MAD robust z-score cutoff")
    ap.add_argument("--ema-alpha", type=float, default=0.3, help="Smoothing factor (0-1, lower=smoother)")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    label_map = {"empty": 0, "standing": 1, "walking": 2}
    files = {"empty": args.empty_csi, "standing": args.standing_csi, "walking": args.walking_csi}

    train_X, val_X, test_X = [], [], []
    train_y, val_y, test_y = [], [], []

    for name, path in files.items():
        label = label_map[name]
        X = process_file(path, name, args)
        Xtr, Xval, Xte = split_windows(X, args.train_frac, args.val_frac)
        train_X.append(Xtr); train_y.append(np.full(len(Xtr), label))
        val_X.append(Xval);  val_y.append(np.full(len(Xval), label))
        test_X.append(Xte);  test_y.append(np.full(len(Xte), label))
        print(f"  split -> train {len(Xtr)} / val {len(Xval)} / test {len(Xte)}\n")

    X_train = np.concatenate(train_X, axis=0)
    y_train = np.concatenate(train_y, axis=0)
    X_val = np.concatenate(val_X, axis=0)
    y_val = np.concatenate(val_y, axis=0)
    X_test = np.concatenate(test_X, axis=0)
    y_test = np.concatenate(test_y, axis=0)

    # Shuffle only WITHIN each split (rows across classes) -- splitting by
    # time already happened per class, so this doesn't leak time across splits.
    rng = np.random.default_rng(args.seed)
    for X, y in ((X_train, y_train), (X_val, y_val), (X_test, y_test)):
        perm = rng.permutation(len(X))
        X[:] = X[perm]
        y[:] = y[perm]

    # z-score normalize per channel using TRAIN stats only
    n_channels = X_train.shape[-1]
    mean = X_train.reshape(-1, n_channels).mean(axis=0)
    std = X_train.reshape(-1, n_channels).std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    out_npz = os.path.join(args.out_dir, "csi_cnn_dataset.npz")
    np.savez_compressed(
        out_npz,
        X_train=X_train.astype(np.float32), y_train=y_train.astype(np.int64),
        X_val=X_val.astype(np.float32), y_val=y_val.astype(np.int64),
        X_test=X_test.astype(np.float32), y_test=y_test.astype(np.int64),
        channel_mean=mean.astype(np.float32), channel_std=std.astype(np.float32),
    )

    meta = {
        "label_map": label_map,
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "target_hz": args.target_hz,
        "trim_edges": args.trim_edges,
        "outlier_thresh": args.outlier_thresh,
        "ema_alpha": args.ema_alpha,
        "input_shape": list(X_train.shape[1:]),
        "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
        "channels_note": "channels = [amplitude per subcarrier] + [calibrated phase per subcarrier], edge-trimmed",
    }
    with open(os.path.join(args.out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("=" * 60)
    print(f"Saved dataset -> {out_npz}")
    print(f"Input shape per sample: {tuple(X_train.shape[1:])}  (time_steps, channels)")
    print(f"train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")
    for name, label in label_map.items():
        print(f"  train class {name}: {(y_train == label).sum()}   "
              f"val: {(y_val == label).sum()}   test: {(y_test == label).sum()}")
    if len(X_train) < 100:
        print("\n[note] Train set is quite small (<100 windows). Consider recording longer "
              "sessions per class, or shortening --window-sec / --stride-sec to get more "
              "(overlapping) windows out of what you already have.")


if __name__ == "__main__":
    main()