# step3e_probe.py
# Question: do the 320 TS2Vec numbers contain ANY information about sensor faults?
#
# We train a very simple classifier on the 320 numbers + the correct answers.
#   finds faults       -> the information is there, Isolation Forest misses it
#   finds (almost) none -> the 320 numbers do not contain it in a usable form
#
# This is only a TEST. It uses the labels, so it is NOT our final detector.

import sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append("ts2vec_repo")
from ts2vec import TS2Vec
from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays
from step3a_anamoly_detection import (encode_cast, find_sensor_faults,
                                      MODEL_FILE, SPLIT_FILE, SEED)

MAX_FAULT = 200    # max fault scans per train cast, so one long fault cannot dominate
MAX_KEPT = 50      # max kept scans per train cast


def get_labels(cast):
    """
    fault: 1 = sensor fault, 0 = no sensor fault
    use  : True = fault or kept scan. False = waiting part (soak, cast end), left out
    """
    fault = np.asarray(find_sensor_faults(cast["y_primary"], cast["y_secondary"]))
    use = (np.asarray(cast["y"]) == 0) | (fault == 1)
    return fault, use


if __name__ == "__main__":
    # ---- 1. Load everything (same as step 3d) ----
    split = np.load(SPLIT_FILE)
    mean, std = split["mean"], split["std"]
    casts = df_to_cast_arrays(pd.read_pickle(CACHE_FILE), FEATURE_COLS)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TS2Vec(input_dims=len(FEATURE_COLS), output_dims=320, device=device)
    model.load(MODEL_FILE)
    print("Model loaded on:", device)
    rng = np.random.default_rng(SEED)

    # ---- 2. Collect training examples: some fault scans, some kept scans ----
    train_vectors, train_labels = [], []
    for name in split["train_names"]:
        fault, use = get_labels(casts[name])
        fault_rows = np.where(fault == 1)[0]
        kept_rows = np.where(use & (fault == 0))[0]

        # pick random rows, but never more than the maximum
        fault_rows = rng.choice(fault_rows, min(MAX_FAULT, len(fault_rows)), replace=False)
        kept_rows = rng.choice(kept_rows, min(MAX_KEPT, len(kept_rows)), replace=False)
        rows = np.concatenate([fault_rows, kept_rows])
        if len(rows) == 0:
            continue                                # nothing usable in this cast

        vectors = encode_cast(model, casts[name]["X"], mean, std)
        train_vectors.append(vectors[rows])
        train_labels.append(fault[rows])

    train_vectors = np.concatenate(train_vectors)
    train_labels = np.concatenate(train_labels)
    print("Training scans:", len(train_labels), "| faults:", int(train_labels.sum()))

    # ---- 3. Train the simple classifier ----
    # StandardScaler: gives all 320 numbers the same scale
    # "balanced": the rare fault class gets more weight
    probe = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=1000, class_weight="balanced"))
    probe.fit(train_vectors, train_labels)

    # ---- 4. Score the test casts (same scans as Part 1 in step 3d) ----
    all_labels, all_scores = [], []
    for name in split["test_names"]:
        fault, use = get_labels(casts[name])
        if not use.any():
            continue
        vectors = encode_cast(model, casts[name]["X"], mean, std)
        all_labels.append(fault[use])
        all_scores.append(probe.predict_proba(vectors[use])[:, 1])   # chance of "fault"

    y_test = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)

    print("\n===== RESULT =====")
    print("Random guessing      :", round(y_test.mean(), 4))
    print("Probe PR-AUC         :", round(average_precision_score(y_test, scores), 4))
    print("From step 3d: ts2vec_score 0.0064 | twin_score 0.1476")