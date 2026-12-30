# step2_ts2vec.py
# Goal: train TS2Vec on ALL casts with 7 sensors
#       (pressure + primary/secondary temperature, conductivity, oxygen).
#
# Step 1: load the labelled table and build the 3D array TS2Vec needs:
#         (n_casts, n_scans, n_sensors)

import numpy as np
import pandas as pd
import torch
import sys
sys.path.append("ts2vec_repo")
from ts2vec import TS2Vec  
import time
import matplotlib.pyplot as plt


from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays

TEST_SHARE = 0.2      # 20 % of the casts are kept away from training
SEED = 42             # same split every run

NORMALIZE = True

if NORMALIZE:
    RUN_NAME = "norm"
else:
    RUN_NAME= "raw"


def stack_casts(cast_list):
    """
    list of 2D arrays (n_scans, n_sensors)  ->  one 3D array (n_casts, max_scans, n_sensors)
    Casts have different lengths, so shorter ones are padded with NaN at the end.
    TS2Vec treats NaN scans as "not there".
    """
    max_scans = max(len(X) for X in cast_list)
    n_sensors = cast_list[0].shape[1]
    data_3d = np.full((len(cast_list), max_scans, n_sensors), np.nan, dtype=np.float32)
    for i, X in enumerate(cast_list):
        data_3d[i, :len(X), :] = X
    return data_3d


def main():
    # ---- 1a. Load the table and cut it into one array per cast ----
    N_EPOCHS =10
    df = pd.read_pickle(CACHE_FILE)
    casts = df_to_cast_arrays(df, FEATURE_COLS)
    MIN_SCANS = 100   # casts shorter than this are too short to learn from

# keep only casts with at least MIN_SCANS scans
    casts = {name: d for name, d in casts.items() if len(d["X"]) >= MIN_SCANS}
    print("Casts after dropping short ones:", len(casts))
    print("Casts:", len(casts), "| columns:", FEATURE_COLS)

    # ---- 1b. Split by WHOLE cast (never scans of one cast in both sets) ----
    names = sorted(casts)
    rng = np.random.default_rng(SEED)
    rng.shuffle(names)
    n_test = int(len(names) * TEST_SHARE)
    test_names = names[:n_test]
    train_names = names[n_test:]
    print("Train casts:", len(train_names), "| Test casts:", len(test_names))

    # ---- 1c. Stack into 3D arrays ----
    X_train = stack_casts([casts[n]["X"] for n in train_names])
    X_test = stack_casts([casts[n]["X"] for n in test_names])

    # ---- 1d. Scale every column to mean 0 / std 1 (numbers from TRAIN only) ----
    if NORMALIZE:

        mean = np.nanmean(X_train, axis=(0, 1) , dtype = np.float64)
        std = np.nanstd(X_train, axis=(0, 1) , dtype = np.float64)
    else:
        mean = np.zeros(len(FEATURE_COLS))
        std = np.ones(len(FEATURE_COLS))      # ones, not zeros: value / 1 = value

    
    X_train = ((X_train - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    # Stop if any value became infinite (for example, after dividing by 0)
    if np.isinf(X_train).any():
        raise ValueError("X_train contains inf values - check the std!")

    print("Run name " , RUN_NAME , " mean " , mean.round(2) , "--STD " ,std.round(2))

    # ---- Check ----
    lengths = [len(casts[n]["X"]) for n in names]
    print("Scans per cast: min", min(lengths), "| median", int(np.median(lengths)),
          "| max", max(lengths))
    print("X_train shape:", X_train.shape, "| X_test shape:", X_test.shape)
    print("Memory X_train: %.2f GB" % (X_train.nbytes / 1e9))
    print("\nPer column after scaling (train):")
    for i, col in enumerate(FEATURE_COLS):
        print(f"  {col:24s} mean {np.nanmean(X_train[:, :, i]):6.3f}"
              f"  std {np.nanstd(X_train[:, :, i]):6.3f}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\nTraining on:", device)

    # Same random start for both runs, so the comparison is fair
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    model = TS2Vec(
        input_dims=len(FEATURE_COLS),  # 7 sensors go in
        output_dims=320,               # each scan becomes a vector of 320 numbers (paper default)
        device=device,
        max_train_length=3000,         # long casts are cut into pieces of 3000 scans -> saves memory
    )

                                  # to measure how long training takes

    start = time.time()                           # remember the start time
    loss_log = model.fit(X_train, n_epochs=N_EPOCHS, verbose=True)   # ONE full pass over all training data
    minutes = (time.time() - start) / 60
    print("Training time: %.1f min" % minutes)
    print("Loss per epoch:", loss_log)            # list with one loss value per epoch

    
    model.save(f"ts2vec_{RUN_NAME}_ep{N_EPOCHS}.pt")

    
    np.savez(f"ts2vec_split_and_scaling_{RUN_NAME}.npz",
             mean=mean, std=std,
             train_names=np.array(train_names), test_names=np.array(test_names))
    print("Saved model + split/scaling info")
    np.save(f"loss_{RUN_NAME}_ep{N_EPOCHS}.npy", np.array(loss_log))
    plt.plot(range(1, len(loss_log) + 1), loss_log, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title(f"TS2Vec training loss ({N_EPOCHS} epochs, 7 sensors)")
    plt.grid(True)
    plt.savefig(f"loss_{RUN_NAME}_ep{N_EPOCHS}.png", dpi=150)   # open this on your laptop after copying it back
    print("Saved model, split/scaling, loss curve")


if __name__ == "__main__":
    main()