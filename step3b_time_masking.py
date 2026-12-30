# step3b_masking_score.py
# Goal: find unusual scans in ONE test cast with timestamp masking.
#       (same as step 3, but WITHOUT the Isolation Forest)
#
# Idea:  1. encode the cast normally
#        2. encode it again with some scans hidden
#        3. big difference = the scan does not fit its neighbours = unusual

import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")               # no screen on phy-1 -> save the plot to a file
import matplotlib.pyplot as plt

sys.path.append("ts2vec_repo")
from ts2vec import TS2Vec
from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays


RUN_NAME = "norm"        # "norm" = normalized model, "raw" = raw model
MODEL_FILE = f"ts2vec_{RUN_NAME}_ep10.pt"                   # made by step 2
SPLIT_FILE = f"ts2vec_split_and_scaling_{RUN_NAME}.npz"     # made by step 2
CAST_NUMBER = 1          # 0 = first cast with a twin disagreement, 1 = second, ...
MIN_FAULT_SCANS = 20     # a cast needs at least this many such scans to be picked


def masking_score(model, X_scaled):
    """
    Give every scan one anomaly score.
    X_scaled has the shape (n_scans, 7).
    """
    n_scans = len(X_scaled)
    X_3d = X_scaled[np.newaxis, :, :]            # (n_scans, 7) -> (1, n_scans, 7)

    # ---- Encode normally: the model sees all scans ----
    normal_vectors = model.encode(X_3d)[0]       # (n_scans, 320)

    score = np.zeros(n_scans)                    # we fill this below

    # ---- Encode 4 more times, each time with other scans hidden ----
    # start = 0 hides scans 0, 4, 8, ...
    # start = 1 hides scans 1, 5, 9, ...
    # After 4 rounds, every scan was hidden exactly once.
    for start in range(4):
        visible = np.ones(n_scans, dtype=bool)   # True = the model can see this scan
        visible[start::4] = False                # hide every 4th scan

        # TS2Vec wants the mask as a torch tensor with the shape (1, n_scans)
        mask = torch.from_numpy(visible[np.newaxis, :]).to(model.device)
        masked_vectors = model.encode(X_3d, mask=mask)[0]

        # Difference = add up the absolute differences of the 320 numbers
        difference = np.abs(normal_vectors - masked_vectors).sum(axis=1)

        # Keep it only for the scans that were hidden in this round
        score[start::4] = difference[start::4]

    return score


if __name__ == "__main__":

    # ---- 1. Load the scaling and the casts ----
    split = np.load(SPLIT_FILE)
    mean = split["mean"]
    std = split["std"]
    test_names = list(split["test_names"])       # casts the model has never seen

    df = pd.read_pickle(CACHE_FILE)
    casts = df_to_cast_arrays(df, FEATURE_COLS)

    # ---- 2. Find test casts where only ONE twin was deleted ----
    fault_casts = []
    for name in test_names:
        fault = casts[name]["y_primary"] != casts[name]["y_secondary"]
        if fault.sum() >= MIN_FAULT_SCANS:
            fault_casts.append(name)
    print("Test casts where only one twin was deleted:", len(fault_casts))

    # ---- 3. Pick one cast and its labels ----
    name = fault_casts[CAST_NUMBER]
    X = casts[name]["X"]
    y = casts[name]["y"]                                             # 1 = deleted
    fault = casts[name]["y_primary"] != casts[name]["y_secondary"]   # only one twin deleted
    waiting = (y == 1) & (fault == False)                            # all other deleted scans
    kept = (y == 0) & (fault == False)                               # good scans
    print("Cast:", name, "| scans:", len(X))

    # ---- 4. Load the trained model ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TS2Vec(input_dims=len(FEATURE_COLS), output_dims=320, device=device)
    model.load(MODEL_FILE)

    # ---- 5. Score every scan with masking ----
    X_scaled = (X - mean) / std                  # same scaling as in step 2
    score = masking_score(model, X_scaled)

    # ---- 6. Unusual scans should have a HIGHER average score than kept scans ----
    print("Average score of KEPT scans    :", round(score[kept].mean(), 3))
    print("Average score of ONE-TWIN scans:", round(score[fault].mean(), 3))
    if waiting.sum() > 0:
        print("Average score of WAITING scans :", round(score[waiting].mean(), 3))

    # ---- 7. Plot: pressure, temperature twins, anomaly score ----
    scans = np.arange(len(X))
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(scans, X[:, 0], linewidth=0.8)
    axes[0].set_ylabel("Pressure (dbar)")
    axes[0].invert_yaxis()                       # deeper = lower
    axes[0].set_title(f"{name}, {RUN_NAME} model  (red = waiting, purple = only one twin deleted)")

    axes[1].plot(scans, X[:, 1], linewidth=0.8, label="temperature")
    axes[1].plot(scans, X[:, 2], linewidth=0.8, label="temperature_secondary")
    axes[1].set_ylabel("Temperature")
    axes[1].legend(loc="upper right")

    axes[2].plot(scans, score, linewidth=0.8, color="black")
    axes[2].set_ylabel("Masking score")
    axes[2].set_xlabel("Scan")

    # Colour the deleted scans in every panel
    for ax in axes:
        ax.fill_between(scans, 0, 1, where=waiting, color="red", alpha=0.2,
                        transform=ax.get_xaxis_transform())
        ax.fill_between(scans, 0, 1, where=fault, color="purple", alpha=0.3,
                        transform=ax.get_xaxis_transform())

    plt.tight_layout()
    plot_file = f"step4_masking_{RUN_NAME}.png"
    plt.savefig(plot_file, dpi=150)
    print("Saved", plot_file)