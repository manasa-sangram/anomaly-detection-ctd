# step3e_std_check.py
# Question: did broken sensor values (like oxygen = -3200) make our saved std too big?
# Fast: no model and no training needed.
#
# Idea: calculate the std again WITHOUT impossible values and compare.
#   saved std 267, clean std 100 -> ratio 2.67 -> the saved std is stretched
#   saved std 101, clean std 100 -> ratio 1.01 -> the saved std is fine

import numpy as np
import pandas as pd

from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays
from step3a_anamoly_detection import SPLIT_FILE

# (lowest, highest) possible value, in the SAME ORDER as FEATURE_COLS.
# Temperature: example range from the QARTOD manual, Test 4 (page 17).
# All other limits are rough starting values -> ask Emil for better ones!
LIMITS = [
    (-5, 600),       # pressure (dbar)
    (-2.5, 40),      # temperature, primary (deg C)
    (-2.5, 40),      # temperature, secondary
    (-1, 70),        # conductivity, primary (mS/cm)
    (-1, 70),        # conductivity, secondary
    (-10, 600),      # oxygen, primary (umol)
    (-10, 600),      # oxygen, secondary
]
MAX_RATIO = 1.2      # more than 20 % too big -> we call it "TOO BIG"


if __name__ == "__main__":
    # ---- 1. Load the saved std and the casts ----
    split = np.load(SPLIT_FILE)
    std = split["std"].ravel()          # ravel = make it a simple list of 7 numbers
    casts = df_to_cast_arrays(pd.read_pickle(CACHE_FILE), FEATURE_COLS)

    # Put all TRAIN casts under each other (never use test casts for this)
    train_X = np.concatenate([casts[name]["X"] for name in split["train_names"]])
    print("Train scans:", len(train_X))

    # ---- 2. Compare saved std and clean std for every sensor ----
    rows = []
    for i, col in enumerate(FEATURE_COLS):
        values = train_X[:, i]
        values = values[~np.isnan(values)]              # remove missing values
        low, high = LIMITS[i]
        possible = (values >= low) & (values <= high)   # True = physically possible

        clean_std = values[possible].std()
        ratio = std[i] / clean_std
        rows.append({
            "sensor": col,
            "saved_std": std[i],
            "clean_std": clean_std,
            "ratio": ratio,
            "impossible": int((~possible).sum()),       # how many impossible values
            "min": values.min(),
            "max": values.max(),
            "verdict": "TOO BIG" if ratio > MAX_RATIO else "ok",
        })

    print(pd.DataFrame(rows).round(3).to_string(index=False))