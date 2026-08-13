import pandas as pd
import numpy as np
import ast
import joblib


MODEL = "svm_csi_distance_model.pkl"
SCALER = "csi_scaler.pkl"

TEST_FILE = "./dataset/20cm.csv"
BASELINE_FILE = "./dataset/no_bottle.csv"


def parse_array(s):
    return np.array(ast.literal_eval(s), dtype=float)


# --------------------------
# Load model
# --------------------------

model = joblib.load(MODEL)
scaler = joblib.load(SCALER)

print("Model loaded")


# --------------------------
# Load baseline
# --------------------------

base = pd.read_csv(BASELINE_FILE)

base_amp = np.stack(
    base["amplitude"].apply(parse_array)
)

baseline_amp = base_amp.mean(axis=0)


print("Baseline loaded")


# --------------------------
# Load test CSI
# --------------------------

df = pd.read_csv(TEST_FILE)

amp = np.stack(
    df["amplitude"].apply(parse_array)
)

phase = np.stack(
    df["phase"].apply(parse_array)
)


print("Testing file:", TEST_FILE)
print("Samples:", len(df))


# --------------------------
# Build features EXACTLY
# --------------------------

predictions = []


for i in range(len(df)):

    amplitude = amp[i]
    phase_wrapped = phase[i]


    phase_unwrapped = np.unwrap(
        phase_wrapped.reshape(1,-1),
        axis=1
    )[0]


    amp_diff = amplitude - baseline_amp


    amp_max = amplitude.max()
    amp_min = amplitude.min()
    amp_mean = amplitude.mean()
    amp_std = amplitude.std()

    phase_mean = phase_unwrapped.mean()
    phase_std = phase_unwrapped.std()


    features = np.concatenate([
        amplitude,
        amp_diff,
        phase_unwrapped,
        phase_unwrapped - np.unwrap(baseline_amp*0),
        [
            amp_max,
            amp_min,
            amp_mean,
            amp_std,
            phase_mean,
            phase_std
        ]
    ])


    features = features.reshape(1,-1)


    features = scaler.transform(features)


    pred = model.predict(features)[0]

    predictions.append(pred)



# --------------------------
# Result
# --------------------------

from collections import Counter

print("\nPrediction result")
print("------------------")

count = Counter(predictions)

print(count)

print(
    "\nFinal:",
    count.most_common(1)[0][0]
)