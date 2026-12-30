# step3f_masked_score.py
# Goal: replace Isolation Forest with TS2Vec's OWN anomaly score.
#
#   Isolation Forest asks: "is this vector RARE?"            (found deep water)
#   Masked score asks    : "does this scan FIT the scans before it?"
#
# How it works, for every scan:
#   vector A = encode the scan while it is HIDDEN  (mask='mask_last')
#   vector B = encode the scan while it is VISIBLE
#   score    = sum of |A - B|      e.g. A=[1, 2], B=[4, 7] -> 3 + 5 = 8 (suspicious)
#
# Settings copied from the TS2Vec authors:
#   github.com/zhihanyue/ts2vec -> tasks/anomaly_detection.py

import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

sys.path.append("ts2vec_repo")
from ts2vec import TS2Vec
from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays
from step3a_anamoly_detection import MODEL_FILE, SPLIT_FILE

QUICK_TEST = True    # True = only 20 casts (do this first!), False = all test casts
CONTEXT = 200        # how many earlier scans the model sees (authors' value)
MA_WINDOW = 21       # moving average length (authors' value)


def masked_score(model, X, mean, std):
    """Return two scores per scan: raw and adjusted (high = suspicious)."""
    data = (X - mean) / std
    # TS2Vec blanks out a WHOLE scan if just one sensor is missing (NaN).
    # So we fill missing values with 0, which is the average after scaling.
    data = np.nan_to_num(data, nan=0.0).astype(np.float32)
    data = data[np.newaxis, :, :]                   # shape: (1 cast, scans, sensors)

    settings = dict(causal=True,                    # only look at the past
                    sliding_length=1,               # one window per scan
                    sliding_padding=CONTEXT,
                    batch_size=256)
    hidden = model.encode(data, mask="mask_last", **settings)[0]    # vector A
    visible = model.encode(data, **settings)[0]                     # vector B
    raw = np.abs(visible - hidden).sum(axis=1)

    # Adjusted: compare each score with the average of the 21 scores BEFORE it.
    # Example: average before = 2, score now = 8 -> (8 - 2) / 2 = 3 -> sudden jump
    average = pd.Series(raw).rolling(MA_WINDOW).mean().shift(1).to_numpy()
    adjusted = (raw - average) / average
    return raw, np.nan_to_num(adjusted, nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    # ---- 1. Load data, model and the results of step 3d ----
    split = np.load(SPLIT_FILE)
    mean, std = split["mean"], split["std"]
    casts = df_to_cast_arrays(pd.read_pickle(CACHE_FILE), FEATURE_COLS)
    res = pd.read_pickle("step3d_scores.pkl")       # has y, fault and the old scores

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TS2Vec(input_dims=len(FEATURE_COLS), output_dims=320, device=device)
    model.load(MODEL_FILE)
    print("Model loaded on:", device)

    # ---- 2. Choose the casts ----
    has_fault = res.groupby("file")["fault"].max()  # 1 = this cast has a marked fault
    if QUICK_TEST:
        names = list(has_fault[has_fault == 1].index[:10]) + \
                list(has_fault[has_fault == 0].index[:10])
    else:
        names = list(has_fault.index)

    # ---- 3. Score every scan of these casts ----
    start = time.time()
    tables = []
    for number, name in enumerate(names, start=1):
        X = casts[name]["X"]
        one_cast = res[res["file"] == name].copy()
        one_cast["masked_raw"], one_cast["masked_adjusted"] = masked_score(model, X, mean, std)
        tables.append(one_cast)
        minutes = (time.time() - start) / 60
        print(f"{number}/{len(names)}  {name}  missing values: {np.isnan(X).any()}"
              f"  ({minutes:.1f} min so far)", flush=True)

    out = pd.concat(tables, ignore_index=True)
    out.to_pickle("step3f_scores_quick.pkl" if QUICK_TEST else "step3f_scores.pkl")

    # ---- 4. Compare all scores on the SAME scans (same rule as Part 1 in step 3d) ----
    use = (out["y"] == 0) | (out["fault"] == 1)
    y_true = out.loc[use, "fault"]
    print("\n===== RESULT =====")
    print("Casts:", len(names), "| fault scans:", int(y_true.sum()))
    print(f"  {'random guessing':16s} {y_true.mean():.4f}")
    for col in ["ts2vec_score", "twin_score", "masked_raw", "masked_adjusted"]:
        print(f"  {col:16s} {average_precision_score(y_true, out.loc[use, col]):.4f}")