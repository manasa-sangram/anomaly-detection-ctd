"""
Compare the two TS2Vec models from step 2 on the same test casts:
    norm = trained on normalized sensor values
    raw  = trained on raw sensor values
"""
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.append("ts2vec_repo")
from ts2vec import TS2Vec
from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays

N_EPOCHS = 10            # must be the same number as in step2_ts2vec.py
N_TRAIN_CASTS = 50       # train casts used to fit the Isolation Forest
SCANS_PER_CAST = 200     # random scans from each of those casts
SEED = 42


def encode_cast(model, X, mean, std):
    """(n_scans, 7) sensor values -> (n_scans, 320) embeddings"""
    X_scaled = (X - mean) / std
    X_3d = X_scaled[np.newaxis, :, :]
    return model.encode(X_3d)[0]


def test_one_model(run_name, casts):
    """Load one model, score all test casts, return PR-AUC, ROC-AUC, share of bad scans."""
    # ---- 1. Load the split, the scaling and the model of this run ----
    split = np.load(f"ts2vec_split_and_scaling_{run_name}.npz")
    mean = split["mean"]
    std = split["std"]
    train_names = list(split["train_names"])
    test_names = list(split["test_names"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TS2Vec(input_dims=len(FEATURE_COLS), output_dims=320, device=device)
    model.load(f"ts2vec_{run_name}_ep{N_EPOCHS}.pt")

    # ---- 2. Fit the Isolation Forest on train casts (no labels) ----
    rng = np.random.default_rng(SEED)
    reference = []
    for name in train_names[:N_TRAIN_CASTS]:
        vectors = encode_cast(model, casts[name]["X"], mean, std)
        n_pick = min(SCANS_PER_CAST, len(vectors))
        rows = rng.choice(len(vectors), size=n_pick, replace=False)
        reference.append(vectors[rows])
    iforest = IsolationForest(n_estimators=200, random_state=SEED)
    iforest.fit(np.concatenate(reference))

    # ---- 3. Score every test cast ----
    all_scores = []
    all_labels = []
    for name in test_names:
        vectors = encode_cast(model, casts[name]["X"], mean, std)
        all_scores.append(-iforest.score_samples(vectors))   # high = unusual
        all_labels.append(casts[name]["y"])                  # 1 = deleted
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)

    return average_precision_score(labels, scores), roc_auc_score(labels, scores), labels.mean()


if __name__ == "__main__":
    df = pd.read_pickle(CACHE_FILE)
    casts = df_to_cast_arrays(df, FEATURE_COLS)

    norm = test_one_model("norm", casts)
    raw = test_one_model("raw", casts)

    print("\n                  PR-AUC   ROC-AUC")
    print(f"normalized        {norm[0]:.3f}    {norm[1]:.3f}")
    print(f"raw               {raw[0]:.3f}    {raw[1]:.3f}")
    print(f"random guessing   {norm[2]:.3f}    0.500")