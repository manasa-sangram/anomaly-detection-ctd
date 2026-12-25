# step3a_encode_one_cast.py
# Goal: load the TS2Vec model trained in step 2 and turn ONE test cast into vectors.
#       Nothing is scored yet. We only look at what comes out of the model.
#
# Needs these files from step 2 in this folder:
#   ts2vec_ctd_ep1.pt               -> the trained model
#   ts2vec_split_and_scaling.npz    -> which casts are train / test + the scaling numbers

import sys
import numpy as np
import pandas as pd
import torch

sys.path.append("ts2vec_repo")      # the TS2Vec code lives in this folder
from ts2vec import TS2Vec

from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays

MODEL_FILE = "ts2vec_ctd_ep1.pt"
SPLIT_FILE = "ts2vec_split_and_scaling.npz"


if __name__ == "__main__":

    # ---- 1. Load what step 2 saved: the split and the scaling numbers ----
    split = np.load(SPLIT_FILE)
    mean = split["mean"]                     # one number per sensor (7 numbers)
    std = split["std"]                       # one number per sensor (7 numbers)
    test_names = list(split["test_names"])   # casts the model has NEVER seen

    print("Test casts:", len(test_names))
    print("Mean per sensor:", mean)
    print("Std per sensor: ", std)

    # ---- 2. Load the table (made with ctdam in step 1b) and cut it into casts ----
    df = pd.read_pickle(CACHE_FILE)
    casts = df_to_cast_arrays(df, FEATURE_COLS)

    # ---- 3. Pick ONE test cast ----
    name = test_names[0]
    X = casts[name]["X"]        # sensor values, shape (n_scans, 7)
    y = casts[name]["y"]        # operator labels from the .idx file: 0 = good, 1 = deleted

    print("\nCast:", name)
    print("X shape (scans, sensors):", X.shape)
    print("Deleted scans:", y.sum(), "of", len(y))

    # ---- 4. Scale it EXACTLY like in step 2 (with the TRAIN numbers) ----
    X_scaled = (X - mean) / std

    # ---- 5. Build the model with the SAME settings as step 2, then load the weights ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TS2Vec(
        input_dims=len(FEATURE_COLS),   # 7 sensors go in
        output_dims=320,                # 320 numbers come out per scan
        device=device,
    )
    model.load(MODEL_FILE)
    print("\nModel loaded on:", device)

    # ---- 6. Encode: every scan becomes a vector of 320 numbers ----
    # TS2Vec wants a 3D array (n_casts, n_scans, n_sensors).
    # We have only 1 cast, so we add an extra axis in front:
    #   (n_scans, 7) -> (1, n_scans, 7)
    X_3d = X_scaled[np.newaxis, :, :]

    vectors_3d = model.encode(X_3d)     # shape (1, n_scans, 320)
    vectors = vectors_3d[0]             # take the one cast out -> (n_scans, 320)

    print("\nInput shape :", X_3d.shape)
    print("Output shape:", vectors_3d.shape)
    print("Vectors of this cast:", vectors.shape)

    # ---- 7. A first look at the vectors ----
    print("\nFirst 5 of the 320 numbers for scan 0:", vectors[0, :5])
    print("NaNs in the vectors:", np.isnan(vectors).sum())
