"""
=====================================================================
ESP32 WiFi CSI -> Object Distance Estimation Pipeline
=====================================================================

WHAT THIS SCRIPT DOES
----------------------
You have 5 CSV files (no_bottle, 5cm, 10cm, 15cm, 20cm), each with 500
rows of WiFi Channel State Information (CSI) captured while a water
bottle sat at a fixed position between two ESP32 boards.

This script:
    1. Loads all CSVs
    2. Parses the stringified raw_csi / amplitude / phase arrays into
       real numpy arrays
    3. Explores the data (counts, subcarrier count, plots)
    4. Analyzes signal stability / noise
    5. Builds ML features
    6. Assembles X (features) / y (distance labels)
    7. Trains baseline models (Random Forest, SVM, KNN)
    8. Evaluates properly, WITHOUT leaking data between train/test
    9. Prints a plain-English verdict on whether distance is
       recoverable from this CSI data, and why (if not)

HOW TO USE
----------
Put this script in the same folder as your `dataset/` directory
(the one containing no_bottle.csv, 5cm.csv, 10cm.csv, 15cm.csv,
20cm.csv), then run:

    python csi_distance_pipeline.py

Plots are saved as PNG files in an `outputs/` folder instead of
popping up windows, so this also works over SSH / headless machines.

IMPORTANT ASSUMPTION CHECK
---------------------------
This script does NOT assume the CSI will cleanly separate the 5
classes. Section 3 (EDA) and Section 7 (evaluation) are exactly the
places where you find out whether it does. Read the printed
commentary — it explains what to look for and what a bad result
usually means physically.
"""

import os
import re
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend, saves to file instead of popup
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    train_test_split,
    GroupKFold,
    cross_val_score,
    cross_val_predict,
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import joblib

# ---------------------------------------------------------------------------
# GLOBAL CONFIG
# ---------------------------------------------------------------------------

DATASET_DIR = "dataset"          # folder containing the 5 CSVs
OUTPUT_DIR = "outputs"           # where plots / results get saved
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Map filenames -> the distance label they represent.
# "no_bottle" is treated as its own class (think of it as "infinite" /
# no-obstruction distance, or simply class 0 depending on how you want
# to frame the problem).
FILES = {
    "no_bottle.csv": "no_bottle",
    "5cm.csv": 5,
    "10cm.csv": 10,
    "15cm.csv": 15,
    "20cm.csv": 20,
}


# =============================================================================
# SECTION 1: LOAD DATA
# =============================================================================

def load_all_csvs(dataset_dir=DATASET_DIR, files=FILES):
    """
    Reads every CSV in `files`, tags each row with its distance label
    and the source filename, and concatenates everything into one
    big DataFrame.

    We keep a `sample_id` and `source_file` column — these are critical
    later for doing a leakage-free train/test split (Section 8).
    """
    frames = []
    for fname, label in files.items():
        path = os.path.join(dataset_dir, fname)
        if not os.path.exists(path):
            print(f"[WARN] Missing file: {path} -- skipping")
            continue
        df = pd.read_csv(path)
        df["distance_label"] = label      # our target variable
        df["source_file"] = fname         # which experiment/file this row came from
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"No CSV files found in '{dataset_dir}'. "
            f"Expected files like: {list(files.keys())}"
        )

    full_df = pd.concat(frames, ignore_index=True)
    full_df["sample_id"] = np.arange(len(full_df))  # unique row id
    print(f"[LOAD] Loaded {len(full_df)} total rows from {len(frames)} files.")
    return full_df


# =============================================================================
# SECTION 2: PARSE CSI STRINGS INTO NUMPY ARRAYS
# =============================================================================

def parse_array_string(s):
    """
    Converts a stringified array like:
        "[1.2, 3.4, 5.6]"     (comma separated, Python-list style)
        "[1.2 3.4 5.6]"       (space separated, numpy-print style)
        "[ 1.2  3.4  5.6 ]"   (numpy print with extra whitespace)
    into a 1-D numpy array of floats.

    ESP32 CSI logging code often dumps numpy arrays with str(arr),
    which does NOT produce valid comma-separated / JSON syntax, so we
    can't just json.loads() or ast.literal_eval() blindly. We try the
    "proper" parse first and fall back to a regex-based float scraper
    which works no matter the separator style.
    """
    if isinstance(s, (list, np.ndarray)):
        return np.asarray(s, dtype=float)

    if pd.isna(s):
        return np.array([])

    s = str(s).strip()

    # Attempt 1: proper Python literal (works if it's "[1.2, 3.4, ...]")
    try:
        val = ast.literal_eval(s)
        return np.asarray(val, dtype=float)
    except (ValueError, SyntaxError):
        pass

    # Attempt 2: regex-scrape every number (handles space-separated,
    # scientific notation, negative signs, numpy print style, etc.)
    numbers = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", s)
    return np.array([float(n) for n in numbers], dtype=float)


def parse_csi_columns(df):
    """
    Applies parse_array_string() to the raw_csi, amplitude, and phase
    columns, and reports how many subcarriers each contains.

    Adds three new columns of type "object" holding numpy arrays:
        raw_csi_arr, amplitude_arr, phase_arr
    """
    print("[PARSE] Parsing raw_csi / amplitude / phase columns... "
          "(this can take a bit for large datasets)")

    df = df.copy()
    df["amplitude_arr"] = df["amplitude"].apply(parse_array_string)
    df["phase_arr"] = df["phase"].apply(parse_array_string)
    df["raw_csi_arr"] = df["raw_csi"].apply(parse_array_string)

    # Sanity-check lengths are consistent within each column
    amp_lens = df["amplitude_arr"].apply(len)
    phase_lens = df["phase_arr"].apply(len)
    raw_lens = df["raw_csi_arr"].apply(len)

    print(f"[PARSE] amplitude length -> unique values: {amp_lens.unique()}")
    print(f"[PARSE] phase length -> unique values: {phase_lens.unique()}")
    print(f"[PARSE] raw_csi length -> unique values: {raw_lens.unique()} "
          f"(should be ~2x amplitude length, since it's [imag,real] pairs)")

    # Drop rows where parsing produced empty / inconsistent arrays
    n_before = len(df)
    good_len = amp_lens.mode()[0] if len(amp_lens.mode()) else 0
    df = df[amp_lens == good_len].reset_index(drop=True)
    n_after = len(df)
    if n_after < n_before:
        print(f"[PARSE] Dropped {n_before - n_after} malformed rows "
              f"(inconsistent subcarrier count).")

    return df, int(good_len)


# =============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================

def eda_sample_counts(df):
    """Prints how many samples exist per distance class."""
    print("\n[EDA] Samples per class:")
    counts = df["distance_label"].value_counts()
    counts = counts.reindex(sorted(counts.index, key=str))
    print(counts)


def eda_subcarrier_count(n_subcarriers):
    print(f"\n[EDA] CSI subcarrier count detected: {n_subcarriers}")
    print("      (ESP32 typically reports 52-114 subcarriers depending on "
          "HT20/HT40 mode and which driver/IDF version you used.)")


def eda_amplitude_phase_plots(df, n_subcarriers):
    """
    Plots average amplitude and average phase vs subcarrier index,
    one line per distance class. If the lines are visually distinct
    and separated, that's a strong hint distance is recoverable from
    CSI. If they overlap heavily, that's an early warning sign.
    """
    classes = sorted(df["distance_label"].unique(), key=lambda x: (isinstance(x, str), x))

    # --- Average amplitude per subcarrier ---
    plt.figure(figsize=(10, 6))
    for cls in classes:
        subset = df[df["distance_label"] == cls]
        amp_matrix = np.stack(subset["amplitude_arr"].values)  # (n_samples, n_subcarriers)
        mean_amp = amp_matrix.mean(axis=0)
        plt.plot(mean_amp, label=str(cls))
    plt.xlabel("Subcarrier index")
    plt.ylabel("Average amplitude")
    plt.title("Average CSI Amplitude vs Subcarrier Index (per distance)")
    plt.legend(title="Distance (cm)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "avg_amplitude_vs_subcarrier.png"), dpi=150)
    plt.close()

    # --- Average phase per subcarrier ---
    plt.figure(figsize=(10, 6))
    for cls in classes:
        subset = df[df["distance_label"] == cls]
        phase_matrix = np.stack(subset["phase_arr"].values)
        mean_phase = phase_matrix.mean(axis=0)
        plt.plot(mean_phase, label=str(cls))
    plt.xlabel("Subcarrier index")
    plt.ylabel("Average phase (radians)")
    plt.title("Average CSI Phase vs Subcarrier Index (per distance)")
    plt.legend(title="Distance (cm)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "avg_phase_vs_subcarrier.png"), dpi=150)
    plt.close()

    # --- Std dev of amplitude per subcarrier (per class) ---
    plt.figure(figsize=(10, 6))
    for cls in classes:
        subset = df[df["distance_label"] == cls]
        amp_matrix = np.stack(subset["amplitude_arr"].values)
        std_amp = amp_matrix.std(axis=0)
        plt.plot(std_amp, label=str(cls))
    plt.xlabel("Subcarrier index")
    plt.ylabel("Std dev of amplitude")
    plt.title("Amplitude Std Dev vs Subcarrier Index (per distance) -- lower = more stable")
    plt.legend(title="Distance (cm)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "std_amplitude_vs_subcarrier.png"), dpi=150)
    plt.close()

    print(f"\n[EDA] Saved plots to '{OUTPUT_DIR}/': "
          "avg_amplitude_vs_subcarrier.png, avg_phase_vs_subcarrier.png, "
          "std_amplitude_vs_subcarrier.png")
    print("      -> Inspect these visually first. If the average-amplitude "
          "curves for different distances are clearly separated (not just "
          "noise-level jitter), CSI likely does encode distance information.")


def eda_pca_scatter(X, y):
    """
    Reduces amplitude features to 2D with PCA and plots a scatter,
    colored by distance class. This is a quick visual gut-check for
    "are the classes separable in feature space at all?"
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(8, 6))
    classes = pd.Series(y).unique()
    for cls in classes:
        mask = np.array(y) == cls
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=str(cls), alpha=0.5, s=15)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    plt.title("PCA of Amplitude Features, Colored by Distance Class")
    plt.legend(title="Distance (cm)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pca_scatter.png"), dpi=150)
    plt.close()
    print(f"[EDA] Saved PCA scatter to '{OUTPUT_DIR}/pca_scatter.png'")
    print("      -> If classes form separate blobs/clusters here, distance is "
          "likely learnable. If everything is one big overlapping cloud, "
          "expect poor classifier accuracy.")


# =============================================================================
# SECTION 4: SIGNAL STABILITY ANALYSIS
# =============================================================================

def stability_analysis(df):
    """
    For each distance class, computes per-subcarrier mean and std dev
    of amplitude across the 500 packets. A subcarrier with high std
    relative to its mean is "noisy" (probably affected by multipath
    fading, ESP32 RF front-end noise, or clock drift) and may hurt
    more than it helps as a feature.

    Returns a DataFrame: one row per (distance, subcarrier), with
    mean, std, and coefficient of variation (CV = std/mean).
    """
    rows = []
    for cls, subset in df.groupby("distance_label"):
        amp_matrix = np.stack(subset["amplitude_arr"].values)  # (n_samples, n_subcarriers)
        mean_per_sc = amp_matrix.mean(axis=0)
        std_per_sc = amp_matrix.std(axis=0)
        cv_per_sc = std_per_sc / (mean_per_sc + 1e-9)  # avoid /0

        for sc_idx in range(amp_matrix.shape[1]):
            rows.append({
                "distance_label": cls,
                "subcarrier": sc_idx,
                "mean_amp": mean_per_sc[sc_idx],
                "std_amp": std_per_sc[sc_idx],
                "cv_amp": cv_per_sc[sc_idx],
            })

    stability_df = pd.DataFrame(rows)

    # Average CV across all classes, per subcarrier -> identifies globally
    # noisy vs stable subcarriers (independent of distance).
    avg_cv = stability_df.groupby("subcarrier")["cv_amp"].mean().sort_values()

    print("\n[STABILITY] Top 10 most STABLE subcarriers (lowest avg coeff. of variation):")
    print(avg_cv.head(10))
    print("\n[STABILITY] Top 10 most NOISY subcarriers (highest avg coeff. of variation):")
    print(avg_cv.tail(10))

    print("""
[STABILITY] Suggested preprocessing based on this:
    1. Drop or down-weight the noisiest subcarriers (often the edge
       subcarriers / guard bands / DC subcarrier -- these are known to
       be unreliable on ESP32 CSI and are commonly excluded).
    2. Apply a moving-average or Hampel filter across consecutive
       packets to smooth out transient multipath noise.
    3. Normalize amplitude per-packet (e.g., divide by that packet's
       total power) so you're comparing *shape* of the CSI curve
       rather than absolute power, which can drift with temperature,
       distance-independent gain changes, etc.
    4. For phase, remember raw CSI phase is usually contaminated by
       random SFO/CFO (sampling/carrier frequency offset) on ESP32 --
       consider using phase *differences between adjacent subcarriers*
       or relative-to-baseline phase instead of raw phase.
""")
    return stability_df


# =============================================================================
# SECTION 5: FEATURE EXTRACTION
# =============================================================================

def build_feature_matrix(df, baseline_label="no_bottle"):
    """
    Builds a per-sample feature vector combining amplitude, phase, and
    difference-from-baseline features.

    Returns:
        X : (n_samples, n_features) numpy array
        y : (n_samples,) array of distance labels
        feature_names : list of strings describing each column of X
        groups : (n_samples,) array of `source_file` -- needed later
                 to do a leakage-free split (Section 8)
    """
    amp_matrix = np.stack(df["amplitude_arr"].values)      # (N, S)
    phase_matrix = np.stack(df["phase_arr"].values)        # (N, S)
    n_subcarriers = amp_matrix.shape[1]

    # --- Baseline (no_bottle) reference, averaged over its 500 packets ---
    baseline_mask = df["distance_label"] == baseline_label
    if baseline_mask.sum() == 0:
        print(f"[FEATURES] WARNING: no rows found for baseline "
              f"'{baseline_label}' -- skipping baseline-diff features.")
        baseline_amp = np.zeros(n_subcarriers)
        baseline_phase = np.zeros(n_subcarriers)
    else:
        baseline_amp = amp_matrix[baseline_mask.values].mean(axis=0)
        baseline_phase = phase_matrix[baseline_mask.values].mean(axis=0)

    # --- Amplitude features ---
    amp_diff_from_baseline = amp_matrix - baseline_amp  # per-subcarrier diff
    amp_max = amp_matrix.max(axis=1, keepdims=True)
    amp_min = amp_matrix.min(axis=1, keepdims=True)
    amp_mean = amp_matrix.mean(axis=1, keepdims=True)
    amp_std = amp_matrix.std(axis=1, keepdims=True)

    # --- Phase features ---
    # Unwrap phase along the subcarrier axis to remove artificial 2*pi jumps
    phase_unwrapped = np.unwrap(phase_matrix, axis=1)
    phase_diff_from_baseline = phase_unwrapped - np.unwrap(baseline_phase[np.newaxis, :], axis=1)
    phase_mean = phase_unwrapped.mean(axis=1, keepdims=True)
    phase_std = phase_unwrapped.std(axis=1, keepdims=True)

    # --- Assemble final feature matrix ---
    # We keep raw per-subcarrier amplitude AND the summary stats AND the
    # baseline-relative diffs, since we don't yet know which will matter.
    X = np.hstack([
        amp_matrix,                 # raw amplitude per subcarrier   (S cols)
        amp_diff_from_baseline,     # amplitude diff vs no_bottle    (S cols)
        phase_unwrapped,            # unwrapped phase per subcarrier (S cols)
        phase_diff_from_baseline,   # phase diff vs no_bottle        (S cols)
        amp_max, amp_min, amp_mean, amp_std,   # 4 scalar summary features
        phase_mean, phase_std,                 # 2 scalar summary features
    ])

    feature_names = (
        [f"amp_sc{i}" for i in range(n_subcarriers)]
        + [f"amp_diff_sc{i}" for i in range(n_subcarriers)]
        + [f"phase_sc{i}" for i in range(n_subcarriers)]
        + [f"phase_diff_sc{i}" for i in range(n_subcarriers)]
        + ["amp_max", "amp_min", "amp_mean", "amp_std", "phase_mean", "phase_std"]
    )

    # Cast labels to strings: distance_label mixes numbers (5, 10, ...) with
    # the string "no_bottle", and scikit-learn classifiers reject that
    # mixed dtype ("Unknown label type"). Using strings for everything
    # keeps this a clean classification problem; convert back to numbers
    # yourself later if you want to treat this as regression instead.
    y = df["distance_label"].astype(str).values
    groups = df["source_file"].values  # which file/experiment each row came from

    print(f"\n[FEATURES] Built feature matrix: X.shape = {X.shape}, "
          f"{len(feature_names)} feature names.")
    print("""
[FEATURES] Which features matter most for localization (general guidance,
confirm with the feature-importance step in Section 7):
    - Amplitude-diff-from-baseline tends to be the strongest signal,
      because it directly captures how much the bottle perturbs the
      channel relative to the empty-path case -- this is the classic
      "device-free sensing" trick.
    - Raw amplitude (not baseline-relative) is weaker because it mixes
      in TX power / AGC / environment effects that have nothing to do
      with the bottle's position.
    - Phase is usually the noisiest raw signal on ESP32 due to
      uncalibrated SFO/CFO, so phase differences (not raw phase) are
      what carry usable information, and even those need care.
    - PCA components of the amplitude-diff features are useful for
      visualization and for reducing dimensionality before feeding a
      small classifier (helps when you have far more subcarrier
      features than the ~2000 total samples you have here).
""")
    return X, y, feature_names, groups


# =============================================================================
# SECTION 6: ML DATASET ASSEMBLY (X, y already built in Section 5)
# =============================================================================
# Nothing extra needed here -- build_feature_matrix() already returns
# X (features) and y (distance_cm labels). This section exists just to
# match the requested pipeline structure; see main() below for the call.


# =============================================================================
# SECTION 7 & 8: ML TRAINING + LEAKAGE-SAFE EVALUATION
# =============================================================================

def explain_leakage_risk():
    print("""
[LEAKAGE WARNING]
Random row-level train/test splitting is NOT safe here.

Why: all 500 packets in (say) 5cm.csv were captured back-to-back in a
single short recording session, with the bottle sitting motionless the
whole time. Consecutive packets are highly correlated (same multipath
environment, same temperature, same clock drift trend, same person
standing nearby, etc). If you randomly shuffle rows into train/test,
the test set will contain packets that are near-duplicates of packets
the model already saw in training. The reported accuracy will look
great but will NOT reflect how well the model generalizes to a *new*
measurement session at the same distance -- it's measuring
"can you recognize packets from a session you've already memorized",
not "can you estimate distance from CSI".

Proper approach used below:
    - Use GroupKFold (or a manual split) with `groups = source_file`,
      OR split each file into a *contiguous* first-N%/last-N% chunk
      (e.g. first 400 packets train, last 100 packets test) rather than
      shuffling. This ensures test packets are temporally separated
      from training packets.
    - Ideally, collect a SECOND recording session per distance (bottle
      removed and replaced) and use that entire session as the test
      set. That is the only way to know if the model generalizes
      beyond one static snapshot in time. This script can't do that
      for you since you only have one file per distance, but the
      time-based split below is the best available proxy.
""")


def leakage_safe_split(df, X, y, groups, test_frac=0.2):
    """
    Splits WITHOUT shuffling: for each source_file (i.e. each distance's
    single recording session), the LAST test_frac of packets (in
    original/timestamp order) go to the test set, the rest go to train.

    This approximates "train on the first part of the session, test on
    a later part of the same session" -- much stricter than a random
    shuffle, though still not as strict as a truly separate session.
    """
    train_idx, test_idx = [], []
    df_reset = df.reset_index(drop=True)

    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        # preserve original (timestamp) order within this file
        idx_sorted = idx[np.argsort(df_reset.loc[idx, "timestamp"].values)]
        n_test = max(1, int(len(idx_sorted) * test_frac))
        train_idx.extend(idx_sorted[:-n_test])
        test_idx.extend(idx_sorted[-n_test:])

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    return (X[train_idx], X[test_idx], y[train_idx], y[test_idx])


def train_and_evaluate(X, y, groups, df):
    """
    Trains Random Forest, SVM, and KNN using:
        (a) a leakage-safe train/test split (time-based, per file)
        (b) GroupKFold cross-validation (grouped by source_file) as a
            sanity check across the whole dataset

    Prints accuracy, classification report, and confusion matrix for
    each model.
    """
    explain_leakage_risk()

    X_train, X_test, y_train, y_test = leakage_safe_split(df, X, y, groups)

    # Scale features -- important for SVM and KNN, harmless for RF.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale"),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)

        if name == "SVM (RBF)":
            joblib.dump(model, "svm_csi_distance_model.pkl")
            joblib.dump(scaler, "csi_scaler.pkl")
            print("[SAVE] SVM model and scaler saved")

        y_pred = model.predict(X_test_s)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=sorted(set(y), key=str))

        print(f"\n===== {name} (time-based holdout) =====")
        print(f"Accuracy: {acc:.3f}")
        print("Confusion matrix (rows=true, cols=predicted):")
        print(cm)
        print(classification_report(y_test, y_pred, zero_division=0))

        results[name] = {"accuracy": acc, "confusion_matrix": cm}

    # --- GroupKFold cross-validation across the WHOLE dataset ---
    # This groups by source_file so that, again, no file's packets ever
    # appear in both train and validation within a fold.
    print("\n[CV] Running GroupKFold cross-validation (grouped by source_file)...")
    print("     NOTE: with only 5 groups (one per file), GroupKFold can use at "
          "most 5 folds, and each fold's test set = one entire distance class,\n"
          "     which is a very strict (and very informative) test.")

    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)

    X_scaled_full = StandardScaler().fit_transform(X)
    for name, model in models.items():
        scores = cross_val_score(model, X_scaled_full, y, groups=groups, cv=gkf)
        print(f"[CV] {name}: fold accuracies = {np.round(scores, 3)}, "
              f"mean = {scores.mean():.3f}")

    return results


def feature_importance_report(X, y, feature_names, top_n=15):
    """Trains a quick RF on all data just to report feature importances
    (for interpretation, not for the final accuracy claim)."""
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    top = importances.sort_values(ascending=False).head(top_n)
    print(f"\n[IMPORTANCE] Top {top_n} most informative features (Random Forest):")
    print(top)

    plt.figure(figsize=(8, 6))
    top.sort_values().plot(kind="barh")
    plt.xlabel("Importance")
    plt.title("Top Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print(f"[IMPORTANCE] Saved plot to '{OUTPUT_DIR}/feature_importance.png'")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    # ---- 1. Load ----
    df = load_all_csvs()

    # ---- 2. Parse ----
    df, n_subcarriers = parse_csi_columns(df)

    # ---- 3. EDA ----
    eda_sample_counts(df)
    eda_subcarrier_count(n_subcarriers)
    eda_amplitude_phase_plots(df, n_subcarriers)

    # ---- 4. Stability analysis ----
    stability_df = stability_analysis(df)

    # ---- 5. Feature extraction ----
    X, y, feature_names, groups = build_feature_matrix(df)

    # Quick PCA visual gut-check using just raw amplitude (easier to interpret)
    amp_only = np.stack(df["amplitude_arr"].values)
    eda_pca_scatter(amp_only, y)

    # ---- 6. (X, y) already assembled above ----

    # ---- 7 & 8. Train + leakage-safe evaluate ----
    results = train_and_evaluate(X, y, groups, df)

    # ---- Bonus: feature importance ----
    feature_importance_report(X, y, feature_names)

    # ---- Final verdict ----
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    best_acc = max(r["accuracy"] for r in results.values())
    n_classes = len(np.unique(y))
    chance = 1.0 / n_classes
    print(f"Best holdout accuracy: {best_acc:.3f}  |  Chance level: {chance:.3f} "
          f"(1/{n_classes} classes)")

    if best_acc > chance + 0.25:
        print("""
=> CSI DOES appear to carry usable distance information for this setup.
   The bottle's position measurably perturbs the amplitude/phase pattern
   enough for a classifier to exploit it beyond chance.
""")
    else:
        print("""
=> Classification accuracy is close to (or barely above) chance level.
   Likely explanations if this happens, in rough order of likelihood:

   1. SINGLE-SESSION CONFOUND: each distance = one uninterrupted recording.
      Any environment drift (temperature, people moving, WiFi congestion)
      over the course of the whole data-collection session can create
      a spurious signal for the *file/time*, not the *distance*, which
      the time-based split above is specifically designed to catch (if
      results here are much worse than a naive shuffle-split, that's
      exactly what's happening).
   2. RESOLUTION TOO FINE: 5cm steps between two fixed ESP32 boards may be
      below the spatial resolution WiFi CSI (wavelength ~12.5cm at 2.4GHz)
      can reliably distinguish, especially with only amplitude/phase
      (no proper multi-antenna AoA or bandwidth-limited ToF ranging).
      Try collapsing to fewer, more separated classes (e.g. no_bottle vs
      bottle-present, or 5-10cm vs 15-20cm) to see if coarser distinctions
      work even if fine ones don't.
   3. FIXED TX/RX GEOMETRY: with both ESP32s fixed and only the bottle
      moving, the *change* in the direct path is subtle unless the
      bottle sits close to the direct line-of-sight Fresnel zone -- small
      geometry changes may barely perturb single-antenna CSI amplitude.
   4. NOISY PHASE: ESP32 CSI phase is known to have large device-specific
      SFO/CFO offsets that swamp any real signal unless carefully
      calibrated -- check whether accuracy improves when phase features
      are dropped entirely and only amplitude-diff-from-baseline is used.
   5. NOT ENOUGH DIVERSITY IN THE FEATURES: try re-running with only
      `amp_diff_from_baseline` features, or only the top-N features from
      the importance report, to see if noise from irrelevant features is
      hurting the model. Also try averaging groups of consecutive packets
      (e.g. every 10 packets -> 1 averaged sample) to reduce packet-level
      noise before classifying.

   RECOMMENDED NEXT STEP: collect at least one more independent session
   per distance (remove and replace the bottle, ideally at a different
   time of day) so you can test on genuinely new data rather than a
   held-out slice of the same session.
""")


if __name__ == "__main__":
    main()