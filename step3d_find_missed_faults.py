# step3d_find_missed_faults.py
# Goal: look at ALL test casts and answer two questions
#   Part 1: does the score find the sensor faults the operators DID mark?   (measured with the labels)
#   Part 2: where does the score see a fault the operators did NOT mark?    (list + plots for an expert to check)
#
# Two scores per scan (high = suspicious):
#   ts2vec_score : TS2Vec vectors + Isolation Forest (same as step 3b)       -> machine learning
#   twin_score   : how much the twin sensors disagree                        -> simple rule, NO machine learning
#
# Why the simple rule? It is the BASELINE. If TS2Vec cannot beat it, the
# machine learning is not adding anything.

import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")               # no screen on phy-1 -> save the plots to files
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

sys.path.append("ts2vec_repo")      # the TS2Vec code lives in this folder
from ts2vec import TS2Vec
from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays

# our OWN functions and settings from step 3a -> no copy-paste needed
from step3a_anamoly_detection import (encode_cast, find_sensor_faults,
                                      MODEL_FILE, SPLIT_FILE,
                                      N_TRAIN_CASTS, SCANS_PER_CAST, SEED)

N_CANDIDATES = 20     # how many "did the operator miss this?" places to list per score
N_PLOTS = 3           # how many of them to plot per score
WINDOW = 400          # scans shown left and right of a candidate in its plot


def twin_score(X, std):
    """
    How much do the twin sensors disagree, scan by scan?
    Columns of X (FEATURE_COLS): 1/2 = temperature, 3/4 = conductivity, 5/6 = oxygen

    Some twins ALWAYS differ by a fixed amount (calibration), e.g. oxygen 400 vs 393
    for the whole cast. That is not a fault, so first we remove the cast's typical
    difference (the median). Then we divide by std so T, C and O2 get the same scale.

    Example (oxygen, typical difference = 7):
      primary   : 400 400 400 345 400
      secondary : 393 393 393 393 393
      diff      :   7   7   7 -48   7
      diff - 7  :   0   0   0 -55   0   -> only the 4th scan disagrees
    """
    sensor_scores = []
    for a, b in [(1, 2), (3, 4), (5, 6)]:           # (primary column, secondary column)
        diff = X[:, a] - X[:, b]
        diff = diff - np.nanmedian(diff)            # remove the fixed offset
        sensor_scores.append(np.abs(diff) / std[a])

    # np.fmax = the larger of two arrays, but it ignores NaN
    # (some casts have no secondary oxygen -> NaN there)
    score = np.fmax(np.fmax(sensor_scores[0], sensor_scores[1]), sensor_scores[2])
    return np.nan_to_num(score, nan=0.0)            # all three NaN -> 0


def plot_candidate(casts, res, name, scan, score_col, file_name):
    """Zoomed plot around ONE suspicious scan: the twins of T, C, O2 and the score."""
    X = casts[name]["X"]
    start = max(scan - WINDOW, 0)
    end = min(scan + WINDOW, len(X))
    scans = np.arange(start, end)

    one_cast = res[res["file"] == name]             # the scores of this cast
    score = one_cast[score_col].to_numpy()[start:end]
    y = one_cast["y"].to_numpy()[start:end]
    fault = one_cast["fault"].to_numpy()[start:end]

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for ax, (a, b, label) in zip(axes[:3], [(1, 2, "Temperature"), (3, 4, "Conductivity"),
                                            (5, 6, "Oxygen")]):
        ax.plot(scans, X[start:end, a], linewidth=0.8, label="primary")
        ax.plot(scans, X[start:end, b], linewidth=0.8, label="secondary")
        ax.set_ylabel(label)
        ax.legend(loc="upper right", fontsize=7)
    axes[3].plot(scans, score, linewidth=0.8, color="black")
    axes[3].set_ylabel(score_col)
    axes[3].set_xlabel("Scan")

    waiting = (y == 1) & (fault == 0)
    for ax in axes:
        ax.axvline(scan, color="green", linestyle="--", linewidth=1)   # the suspicious scan
        ax.fill_between(scans, 0, 1, where=waiting, color="red", alpha=0.2,
                        transform=ax.get_xaxis_transform())
        ax.fill_between(scans, 0, 1, where=(fault == 1), color="purple", alpha=0.3,
                        transform=ax.get_xaxis_transform())

    pressure = X[scan, 0]
    axes[0].set_title(f"{name}  scan {scan}  ({pressure:.1f} dbar)\n"
                      "green = suspicious + KEPT by operator, red/purple = deleted")
    plt.tight_layout()
    plt.savefig(file_name, dpi=120)
    plt.close()                                     # free memory, we make many plots


if __name__ == "__main__":

    # ---- 1. Load split, table and model (same as step 3a) ----
    split = np.load(SPLIT_FILE)
    mean = split["mean"]
    std = split["std"]
    train_names = list(split["train_names"])
    test_names = list(split["test_names"])

    df = pd.read_pickle(CACHE_FILE)
    casts = df_to_cast_arrays(df, FEATURE_COLS)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TS2Vec(input_dims=len(FEATURE_COLS), output_dims=320, device=device)
    model.load(MODEL_FILE)
    print("Model loaded on:", device)

    # ---- 2. Fit the Isolation Forest on train vectors (same as step 3a) ----
    rng = np.random.default_rng(SEED)
    reference = []
    for name in train_names[:N_TRAIN_CASTS]:
        vectors = encode_cast(model, casts[name]["X"], mean, std)
        n_pick = min(SCANS_PER_CAST, len(vectors))
        rows = rng.choice(len(vectors), size=n_pick, replace=False)
        reference.append(vectors[rows])
    reference = np.concatenate(reference)

    iforest = IsolationForest(n_estimators=200, random_state=SEED)
    iforest.fit(reference)

    # ---- 3. Score every scan of EVERY test cast with both scores ----
    tables = []                                     # one small table per cast
    for name in test_names:
        X = casts[name]["X"]
        y_primary = casts[name]["y_primary"]
        y_secondary = casts[name]["y_secondary"]

        one_cast = pd.DataFrame({
            "file": name,
            "scan": np.arange(len(X)),
            "pressure": X[:, 0],
            "y": casts[name]["y"],                                  # 1 = deleted (any reason)
            "fault": find_sensor_faults(y_primary, y_secondary),    # 1 = only one twin deleted
            "ts2vec_score": -iforest.score_samples(encode_cast(model, X, mean, std)),
            "twin_score": twin_score(X, std),
        })
        tables.append(one_cast)

    res = pd.concat(tables, ignore_index=True)      # glue all casts into one table
    res.to_pickle("step3d_scores.pkl")
    print("Scored scans:", len(res), "from", len(test_names), "test casts")

    score_cols = ["ts2vec_score", "twin_score"]

    # ---- 4. PART 1: does the score find the faults the operators marked? ----
    # Positives = sensor-fault scans, negatives = kept scans.
    # The waiting parts (deleted, but not a fault) are left out: they are not faults.
    use = (res["y"] == 0) | (res["fault"] == 1)
    y_part1 = res.loc[use, "fault"]

    print("\n===== PART 1: finding the faults the operators marked =====")
    print("Fault scans:", y_part1.sum(), "| kept scans:", (y_part1 == 0).sum())
    print("PR-AUC by random guessing:", round(y_part1.mean(), 4))
    for col in score_cols:
        pr_auc = average_precision_score(y_part1, res.loc[use, col])
        print(f"  {col:13s} PR-AUC: {pr_auc:.4f}")
    print("(higher = better. Note: faults the operators MISSED count as wrong here!)")

    # ---- 5. PART 2: suspicious places the operators KEPT ----
    # For every cast take its ONE most suspicious kept scan (so one cast cannot
    # fill the whole list), then keep the N_CANDIDATES highest over all casts.
    kept = res[res["y"] == 0]

    print("\n===== PART 2: suspicious places the operators kept =====")
    top_files = {}
    for col in score_cols:
        best_rows = kept.groupby("file")[col].idxmax()   # row number of the max per cast
        candidates = kept.loc[best_rows].sort_values(col, ascending=False).head(N_CANDIDATES)
        candidates.to_csv(f"step3d_candidates_{col}.csv", index=False)
        top_files[col] = set(candidates["file"])

        print(f"\nTop {N_CANDIDATES} by {col}:")
        print(candidates[["file", "scan", "pressure", "ts2vec_score", "twin_score"]]
              .round(3).to_string(index=False))

        for i in range(min(N_PLOTS, len(candidates))):
            row = candidates.iloc[i]
            file_name = f"step3d_{col}_candidate_{i + 1}.png"
            plot_candidate(casts, res, row["file"], int(row["scan"]), col, file_name)
            print("  saved", file_name)

    both = top_files["ts2vec_score"] & top_files["twin_score"]     # & = in BOTH sets
    print("\nCasts in the top list of BOTH scores (strongest candidates):", len(both))
    for name in sorted(both):
        print("  ", name)
