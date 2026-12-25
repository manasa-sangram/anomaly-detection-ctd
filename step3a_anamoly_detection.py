import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")               # no screen on phy-1 -> save the plot to a file
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest


sys.path.append("ts2vec_repo")

from ts2vec import TS2Vec


from step1b_labels import CACHE_FILE , FEATURE_COLS , df_to_cast_arrays


MODEL_FILE = "ts2vec_ctd_ep1.pt"
SPLIT_FILE = "ts2vec_split_and_scaling.npz"
N_TRAIN_CASTS = 50       # how many train casts we use to learn "normal"
SCANS_PER_CAST = 200     # random scans taken from each of those casts
SEED = 42                # same random picks every run
CAST_NUMBER = 1          # 0 = first cast with a sensor fault, 1 = second, ... (try others!)
MIN_FAULT_SCANS = 20     # a cast needs at least this many fault scans to be picked
                         # (a few scans can differ just because two ranges end slightly apart)


def encode_cast(model , X , mean , std):
    X_scaled = (X - mean) / std              # same scaling as in step 2
    X_3d = X_scaled[np.newaxis, :, :]        # (n_scans, 7) -> (1, n_scans, 7)
    vectors_3d = model.encode(X_3d)          # (1, n_scans, 320)
    return vectors_3d[0]


def find_sensor_faults(y_primary, y_secondary):
    """
    The CTD has twin sensors (primary + secondary).
      CTD waiting (soak, bottom stop) -> operator deletes BOTH twins
      one sensor broken               -> operator deletes only ONE twin
    So: a scan is a real sensor fault if exactly one twin is deleted.

    Example:
      y_primary   : 0 0 0 0 1 1
      y_secondary : 0 1 1 0 1 1
      fault       : 0 1 1 0 0 0      (last two: both deleted = waiting, not a fault)

    Returns an array with 1 = sensor fault, 0 = not a fault.
    """
    fault = (y_primary != y_secondary)       # != means "not the same" -> True / False
    return fault.astype(int)                 # True / False -> 1 / 0


if __name__ == "__main__":

    #Performing the same scaling done with the training data

    split = np.load(SPLIT_FILE)
    mean = split["mean"]

    std = split["std"]
    
    train_names = list(split["train_names"])
    test_names = list(split["test_names"])  # casts the model has never seen

    print("Test casts that the model has never seen" , len(test_names))
    print("Mean per sensor" , mean)
    print("STD per sensor" , std)

    #2. Loading the table created in step1b

    df= pd.read_pickle(CACHE_FILE)
    casts = df_to_cast_arrays(df , FEATURE_COLS)


    # ---- Find test casts where ONE twin sensor was broken (real sensor fault) ----
    fault_casts = []
    for name in test_names:
        fault = find_sensor_faults(casts[name]["y_primary"], casts[name]["y_secondary"])
        if fault.sum() >= MIN_FAULT_SCANS:
            fault_casts.append(name)

    print("Test casts with a sensor fault:", len(fault_casts), "of", len(test_names))

    one_test_cast = fault_casts[CAST_NUMBER]
    X = casts[one_test_cast]["X"]  #sensor calues , shape
    # the labels are from the operator
    y = casts[one_test_cast]["y"]  # idx file labels 0 = good , 1 = deleted
    y_primary = casts[one_test_cast]["y_primary"]       # 1 = primary twin deleted
    y_secondary = casts[one_test_cast]["y_secondary"]   # 1 = secondary twin deleted
    fault = find_sensor_faults(y_primary, y_secondary)  # 1 = only ONE twin deleted

    print("TEST CAST" , one_test_cast)
    print("X Shape ( scans , sensors)" , X.shape)
    print("Deleted scans " , y.sum() , "of" , len(y))
    print("  sensor-fault scans (only one twin deleted):", fault.sum())
    print("    only PRIMARY deleted  :", ((y_primary == 1) & (y_secondary == 0)).sum())
    print("    only SECONDARY deleted:", ((y_primary == 0) & (y_secondary == 1)).sum())


    #X_scaled =( X - mean) / std

    #building the model exactly like step2 

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = TS2Vec(input_dims=len(FEATURE_COLS) , 
    output_dims=320,                # 320 numbers come out per scan
        device=device,)
    model.load(MODEL_FILE)
    print("\nModel loaded on:", device)

# -Encode: every scan becomes a vector of 320 numbers ----
    # TS2Vec wants a 3D array (n_casts, n_scans, n_sensors).
    # We have only 1 cast, so we add an extra axis in front:
    #   (n_scans, 7) -> (1, n_scans, 7)
    #X_3d = X_scaled[np.newaxis, :, :]

    #vector_3d = model.encode(X_3d)
    
    #vectors = vector_3d[0]

    #print("\nInput shape :", X_3d.shape)
    #print("Output shape:", vector_3d.shape)
    #print("Vectors of this cast:", vectors.shape)

    # ----A first look at the vectors ----
    #print("\nFirst 5 of the 320 numbers for scan 0:", vectors[0, :5])
    #print("NaNs in the vectors:", np.isnan(vectors).sum())




    #Step-2 Turning each of the 320 numbers into one anomaly score
    #Uses no labels

    # ---- 2. Collect "normal" vectors from TRAIN casts ----
    # train_names was already shuffled in step 2, so the first 50 are a random mix.
    # We take only 200 random scans per cast: 50 x 200 = 10,000 vectors is plenty
    # for the Isolation Forest and keeps it fast.
    rng = np.random.default_rng(SEED)
    reference = []                           # one small array per train cast

    for name in train_names[:N_TRAIN_CASTS]:
        vectors = encode_cast(model, casts[name]["X"], mean, std)
        n_pick = min(SCANS_PER_CAST, len(vectors))                   # short casts: take all
        rows = rng.choice(len(vectors), size=n_pick, replace=False)  # random row numbers
        reference.append(vectors[rows])

    reference = np.concatenate(reference)    # glue them together -> (n_vectors, 320)
    print("Reference vectors from train casts:", reference.shape)

    # ---- 3. Fit the Isolation Forest on the train vectors (NO labels) ----
    iforest = IsolationForest(n_estimators=200, random_state=SEED)
    iforest.fit(reference)

    # ---- 4. Score every scan of ONE test cast ----
    # (X and y of one_test_cast were already picked above)
    name = one_test_cast

    test_vectors = encode_cast(model, X, mean, std)
    # score_samples gives HIGH numbers for NORMAL scans.
    # We want high = unusual, so we flip the sign.
    score = -iforest.score_samples(test_vectors)

    print("\nCast:", name)
    print("Scores:", score.shape, "| min %.3f | max %.3f" % (score.min(), score.max()))

    # ---- 5. First check against the operator labels ----
    # If the model agrees with the operators, fault scans should score HIGHER than kept scans.
    waiting = (y == 1) & (fault == 0)        # deleted, but NOT a sensor fault (both twins / flag)
    print("Average score of KEPT scans          :", round(score[y == 0].mean(), 4))
    print("Average score of SENSOR-FAULT scans  :", round(score[fault == 1].mean(), 4))
    if waiting.sum() > 0:
        print("Average score of other DELETED scans :", round(score[waiting].mean(), 4))

    # ---- 6. Plot: sensors on top, score below, operator deletions in red ----
    scans = np.arange(len(X))
    fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True)   # 5 panels below each other

    axes[0].plot(scans, X[:, 0], linewidth=0.8)
    axes[0].set_ylabel("Pressure (dbar)")
    axes[0].invert_yaxis()                   # deeper = lower, like a real profile

    axes[1].plot(scans, X[:, 1], linewidth=0.8, label="temperature")
    axes[1].plot(scans, X[:, 2], linewidth=0.8, label="temperature_secondary")
    axes[1].set_ylabel("Temperature")
    axes[1].legend(loc="upper right")

    # columns of X follow FEATURE_COLS: 3 = conductivity, 4 = conductivity_secondary
    axes[2].plot(scans, X[:, 3], linewidth=0.8, label="conductivity")
    axes[2].plot(scans, X[:, 4], linewidth=0.8, label="conductivity_secondary")
    axes[2].set_ylabel("Conductivity")
    axes[2].legend(loc="upper right")

    # 5 = oxygen, 6 = oxygen_secondary
    axes[3].plot(scans, X[:, 5], linewidth=0.8, label="oxygen")
    axes[3].plot(scans, X[:, 6], linewidth=0.8, label="oxygen_secondary")
    axes[3].set_ylabel("Oxygen")
    axes[3].legend(loc="upper right")

    axes[4].plot(scans, score, linewidth=0.8, color="black")
    axes[4].set_ylabel("Anomaly score")
    axes[4].set_xlabel("Scan")

    # Background colours:
    #   red    = deleted, but not a sensor fault (CTD waiting, both twins deleted)
    #   purple = sensor fault (only ONE twin deleted) -> this is what we want the model to find
    # transform=... means: y from 0 to 1 = the full height of the panel
    for ax in axes:
        ax.fill_between(scans, 0, 1, where=waiting, color="red", alpha=0.2,
                        transform=ax.get_xaxis_transform())
        ax.fill_between(scans, 0, 1, where=(fault == 1), color="purple", alpha=0.3,
                        transform=ax.get_xaxis_transform())

    axes[0].set_title(f"{name}  (red = both twins deleted, purple = only one twin deleted)")
    plt.tight_layout()
    plt.savefig("step3b_sensor_fault_cast.png", dpi=150)   # new name -> the old plots are kept
    print("\nSaved step3b_sensor_fault_cast.png")

    






