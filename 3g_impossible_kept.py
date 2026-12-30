# step3g_impossible_kept.py
# Question: how many physically IMPOSSIBLE values did the operators keep?
# Every one is a very likely missed fault -> a small "answer key" of missed faults.
# No machine learning here, just a range check. Uses ALL casts (train and test).

import numpy as np
import pandas as pd
from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays
from step3a_anamoly_detection import SPLIT_FILE
from step3e_std_check import LIMITS                 # same limits as before

if __name__ == "__main__":
    casts = df_to_cast_arrays(pd.read_pickle(CACHE_FILE), FEATURE_COLS)
    split = np.load(SPLIT_FILE)
    test_names = set(split["test_names"])

    rows = []
    for name, cast in casts.items():
        X = cast["X"]
        kept = np.asarray(cast["y"]) == 0           # True = operator kept this scan
        for i, col in enumerate(FEATURE_COLS):
            low, high = LIMITS[i]
            bad = (X[:, i] < low) | (X[:, i] > high)    # NaN gives False -> ignored
            if not bad.any():
                continue
            bad_kept = np.where(bad & kept)[0]      # scan numbers: impossible AND kept
            rows.append({
                "file": name,
                "set": "test" if name in test_names else "train/other",
                "sensor": col,
                "impossible": int(bad.sum()),
                "deleted": int((bad & ~kept).sum()),
                "KEPT": len(bad_kept),
                "first_kept_scan": bad_kept[0] if len(bad_kept) else -1,
                "pressure": X[bad_kept[0], 0] if len(bad_kept) else np.nan,
                "worst_min": X[bad, i].min(),
                "worst_max": X[bad, i].max(),
            })

    if not rows:
        print("No impossible values found.")
    else:
        table = pd.DataFrame(rows).sort_values("KEPT", ascending=False)
        table.to_csv("step3g_impossible_kept.csv", index=False)
        print(table.round(2).to_string(index=False))
        print("\nImpossible values:", table["impossible"].sum(),
              "| deleted by operator:", table["deleted"].sum(),
              "| KEPT by operator:", table["KEPT"].sum())
        print("Casts with kept impossible values:", table.loc[table["KEPT"] > 0, "file"].nunique())