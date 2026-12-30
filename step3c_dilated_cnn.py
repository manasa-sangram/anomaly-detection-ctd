# step3c_dilated_cnn.py
# Goal: understand the dilated CNN inside our trained TS2Vec model.
#       No training here. We only look at ONE test cast.
#
# Part A: how far does each layer of the network look?
# Part B: which neighbours really influence the embedding of one scan?
# Part C: contextual consistency - does the same scan get a similar
#         embedding when the model sees a different part of the cast?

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
CAST_NUMBER = 0          # 0 = first test cast, 1 = second, ...


def encode(model, X_scaled):
    """(n_scans, 7) sensor values -> (n_scans, 320) embeddings"""
    return model.encode(X_scaled[np.newaxis, :, :])[0]


def similarity(a, b):
    """
    Compare embeddings row by row (this is called cosine similarity).
    1 = same direction (very similar), 0 = nothing in common
    """
    top = (a * b).sum(axis=1)
    bottom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return top / bottom


if __name__ == "__main__":

    # ---- 1. Load the scaling, one test cast and the trained model ----
    split = np.load(SPLIT_FILE)
    name = list(split["test_names"])[CAST_NUMBER]
    df = pd.read_pickle(CACHE_FILE)
    casts = df_to_cast_arrays(df, FEATURE_COLS)
    X_scaled = (casts[name]["X"] - split["mean"]) / split["std"]
    n_scans = len(X_scaled)
    print("Cast:", name, "| scans:", n_scans)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TS2Vec(input_dims=len(FEATURE_COLS), output_dims=320, device=device)
    model.load(MODEL_FILE)

    # ---- PART A: how far does each block look? ----
    print("\nPART A: the blocks of the dilated CNN")
    blocks = model.net.module.feature_extractor.net   # the 11 blocks inside TS2Vec
    context = 1                                       # we start with the scan itself
    for number, block in enumerate(blocks):
        dilation = block.conv1.conv.dilation[0]       # the gap between two neighbours
        # Each block has 2 convolutions. Each one looks "dilation" scans
        # to the left and "dilation" scans to the right.
        context = context + 2 * (2 * dilation)
        print(f"  block {number:2d}: gap {dilation:5d} scans -> sees {context:5d} scans in total")

    # ---- PART B: change ONE scan and see which embeddings react ----
    middle = n_scans // 2
    X_changed = X_scaled.copy()
    X_changed[middle] = X_changed[middle] + 1         # small change in all 7 sensors

    before = encode(model, X_scaled)
    after = encode(model, X_changed)
    reaction = np.abs(after - before).sum(axis=1)     # one number per scan

    print("\nPART B: we changed only scan", middle)
    distance = np.abs(np.arange(n_scans) - middle)    # how far is each scan from it?
    for limit in [0, 10, 100, 1000]:
        share = reaction[distance <= limit].sum() / reaction.sum()
        print(f"  reaction within {limit:4d} scans: {share:.0%}")

    # ---- PART C: the same scans in two different contexts ----
    # piece 1 = first two thirds of the cast, piece 2 = last two thirds
    # The middle third is in BOTH pieces.
    third = n_scans // 3
    vectors_1 = encode(model, X_scaled[0 : 2 * third])
    vectors_2 = encode(model, X_scaled[third : 3 * third])

    same_scans_1 = vectors_1[third:]                  # middle third, seen in piece 1
    same_scans_2 = vectors_2[:third]                  # middle third, seen in piece 2

    # For comparison: mix the order, so we compare DIFFERENT scans
    rng = np.random.default_rng(42)
    mixed = rng.permutation(third)

    print("\nPART C: contextual consistency (1 = very similar)")
    print("  same scan, two contexts :", round(similarity(same_scans_1, same_scans_2).mean(), 3))
    print("  two different scans     :", round(similarity(same_scans_1, same_scans_2[mixed]).mean(), 3))

    # ---- Plot of part B ----
    plt.figure(figsize=(12, 4))
    plt.plot(np.arange(n_scans) - middle, reaction, linewidth=0.8)
    plt.yscale("log")                                 # log scale: small reactions stay visible
    plt.xlabel("Distance from the changed scan (scans)")
    plt.ylabel("Reaction of the embedding")
    plt.title(f"{name}, {RUN_NAME} model: which scans react when ONE scan changes?")
    plt.tight_layout()
    plot_file = f"step5_dilated_cnn_{RUN_NAME}.png"
    plt.savefig(plot_file, dpi=150)
    print("\nSaved", plot_file)