from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

from visualize_data import dataframe_access, read_idx_ranges
from collections import Counter


if __name__ == "__main__":

    # ==========================================================
    # STEP 1: Load the CTD data (all casts in one table)
    # ==========================================================
    df = dataframe_access()
    print("\nDataframe loaded:", df.shape)
    print("DATFRAME COLUMNS" , df.columns.tolist())

    # Folder that holds the .cnv and .idx files.
    # Linux path -> no "C:\..." here.
    # Change this if your folder is somewhere else.
    DATA_DIR = Path(__file__).parent / "CTD_DATA_CORRECT"

    SCORES_DIR = Path(__file__).parent / "model_scores"
    SCORES_DIR.mkdir(exist_ok=True)


    # ==========================================================
    # STEP 2: Find all .idx files
    # ==========================================================
    # idx_files = { "cast name": path to its .idx file }
    idx_files = {}
    for root, dirs, files in os.walk(DATA_DIR):
        for filename in files:
            if filename.lower().endswith(".idx"):   # .idx and .IDX both work
                idx_path = Path(root) / filename
                idx_files[idx_path.stem] = idx_path

    print("IDX files found:", len(idx_files))

    
    param_counts = Counter()

    for cast_name, idx_path in idx_files.items():
                for item in read_idx_ranges(idx_path):
                    if item["delete"] == 1:
                        n_rows = item["end"] - item["start"] + 1    # length of this bad range
                        for p in item["outlier_parameters"]:
                                param_counts[p] += n_rows
    for name, count in param_counts.most_common(15):
                    print(f"{name:20s} {count:>10,} bad rows")
    # ==========================================================
    # CHECK: Is df "temperature" the primary (t090C) or secondary (t190C) sensor?
    # ==========================================================
    cast = "EMB311_001-01_CTD_0002"

    # The .cnv file has the same name as the .idx file, only the ending differs
       # Search the whole data folder for the .cnv file with this cast name.
    # .suffix.lower() -> finds both ".cnv" and ".CNV" (important on Linux)
    cnv_path = None
    for p in DATA_DIR.rglob("*"):
        if p.stem == cast and p.suffix.lower() == ".cnv":
            cnv_path = p
            break                      # found it -> stop searching

    if cnv_path is None:
        raise FileNotFoundError(f"No .cnv file found for {cast}")

    print("Found .cnv file:", cnv_path)   # shows where it really is

    # Read all lines of the .cnv file
    with open(cnv_path, encoding="latin-1") as f:
        lines = f.readlines()

    # Find the line "*END*" -> the data starts on the next line
    end_line = next(i for i, line in enumerate(lines) if line.strip() == "*END*")
    first_row = lines[end_line + 1].split()     # first data row, split into values

    # The first row of this cast in df
    df_first = df[df["file"].str.contains(cast)].iloc[0]

    print("\n--- TEMPERATURE ---")
    print("t090C (primary):   ", first_row[1])
    print("t190C (secondary): ", first_row[2])
    print("df temperature:    ", df_first["temperature"])

    print("\n--- CONDUCTIVITY ---")
    print("c0mS/cm (primary):  ", first_row[3])
    print("c1mS/cm (secondary):", first_row[4])
    print("df conductivity:    ", df_first["conductivity"])
    # ==========================================================
    # STEP 3: Create ground truth labels from the .idx files
    # ==========================================================
    # y_true:  0 = good row,  1 = bad row,  -1 = no matching .idx file
    df["y_true"] = -1

    # cast_groups = { "cast name": row numbers of that cast in df }
    cast_groups = {
        Path(filename).stem: indices
        for filename, indices in df.groupby("file", sort=False).groups.items()
    }

    matched_count = 0
    for cast_name, idx_path in idx_files.items():
        indices = cast_groups.get(cast_name)
        if indices is None:          # .idx file has no matching cast -> skip
            continue

        ranges = read_idx_ranges(idx_path)
        labels = np.zeros(len(indices), dtype=int)   # start: every row good

        # Mark every "delete" range as bad
        for item in ranges:
            if item["delete"] == 1:
                start = max(0, item["start"] - 1)    # .idx counts from 1, Python from 0
                end = min(len(labels), item["end"])
                if start < end:
                    labels[start:end] = 1

        df.loc[indices, "y_true"] = labels
        matched_count += 1

    print("\nMatched casts labelled:", matched_count)
    print("Label counts:")
    print(df["y_true"].value_counts().sort_index())

    # ==========================================================
    # STEP 4: Split into train / test BY CAST
    # ==========================================================
    # A whole cast goes either to train or to test, never both.
    files = df["file"].unique()
    rng = np.random.default_rng(42)          # fixed seed -> same split every run
    shuffled_files = rng.permutation(files)

    n_train = int(0.80 * len(shuffled_files))
    train_files = shuffled_files[:n_train]
    test_files = shuffled_files[n_train:]

    train = df[df["file"].isin(train_files)].copy()
    test = df[df["file"].isin(test_files)].copy()

    assert set(train["file"]).isdisjoint(set(test["file"]))   # no overlap

    print("\nTraining casts:", train["file"].nunique())
    print("Test casts:", test["file"].nunique())

    # ==========================================================
    # STEP 5: Train + test one model per (mode, sensor)
    # ==========================================================
    # 2 modes x 3 sensors = 6 models
    sensors = ["temperature", "conductivity", "pressure"]
    modes = ["supervised", "unsupervised"]

    models = {}     # the trained models
    results = []    # one row of scores per model
    curves = {}     # data for the PR-curve plot

    for mode in modes:
        for sensor in sensors:
            # Everything below is INSIDE both loops,
            # so it runs 6 times (once per model).

            print(f"\n========== {mode.upper()} - {sensor.upper()} ==========")

            # ---- 5a. Pick the training rows ----
            if mode == "supervised":
                # Only GOOD rows from the training casts
                train_rows = train[train["y_true"] == 0]
            else:
                # All labelled rows (good + bad) from all casts
                train_rows = df[df["y_true"].isin([0, 1])]

            # Remove rows where THIS sensor has no value (NaN).
            # Important for conductivity: it is missing in many casts.
            train_rows = train_rows.dropna(subset=[sensor])

            # [[sensor]] (double brackets) keeps it a table with 1 column.
            # sklearn needs a table, not a single list.
            X_train = train_rows[[sensor]]
            print("Training rows:", len(X_train))

            if len(X_train) == 0:
                print("No training rows -> model skipped")
                continue

            # ---- 5b. Train the model ----
            model = IsolationForest(
                n_estimators=700,
                max_samples=2048,
                contamination="auto",
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_train)
            models[(mode, sensor)] = model

            # ---- 5c. Pick the test rows ----
            # Same test casts for both modes -> fair comparison.
            # Only labelled rows (0 or 1) where this sensor has a value.
            test_rows = test[test["y_true"].isin([0, 1])].dropna(subset=[sensor])
            X_test = test_rows[[sensor]]
            y_test = test_rows["y_true"].to_numpy()

            if len(X_test) == 0:
                print("No test rows -> evaluation skipped")
                continue

            # ---- 5d. Score the test rows ----
            # decision_function: low = anomalous.
            # The minus sign flips it: high = anomalous.
            anomaly_scores = -model.decision_function(X_test)

            # PR-AUC / ROC-AUC only work if test has good AND bad rows
            if len(np.unique(y_test)) == 2:
                pr_auc = average_precision_score(y_test, anomaly_scores)
                roc_auc = roc_auc_score(y_test, anomaly_scores)
            else:
                pr_auc = np.nan
                roc_auc = np.nan

            print("Test casts:", test_rows["file"].nunique())
            print("Test rows:", len(test_rows))
            print("Bad-row share:", round(y_test.mean(), 4))
            print("PR-AUC:", pr_auc)
            print("ROC-AUC:", roc_auc)

            # ---- 5e. Save the results ----
            results.append({
                "mode": mode,
                "sensor": sensor,
                "PR_AUC": pr_auc,
                "ROC_AUC": roc_auc,
                "test_rows": len(test_rows),
                "bad_row_share": y_test.mean(),
            })
            curves[(mode, sensor)] = (y_test, anomaly_scores, pr_auc)

             # ---- 5f. NEW: find the cut-off + save the scores ----
            # The model only gives a SCORE per row. To say "bad" or "good"
            # we need a cut-off. We pick the cut-off with the best F1 score
            # (F1 = balance between precision and recall).

            if len(np.unique(y_test)) == 2:
                precision, recall, thresholds = precision_recall_curve(y_test, anomaly_scores)
                f1 = 2 * precision * recall / (precision + recall + 1e-12)
                best = np.argmax(f1[:-1])          # last point has no threshold
                best_threshold = thresholds[best]
                print("Best F1:", round(f1[best], 4), "at cut-off", round(best_threshold, 4))

                # One row per test row: where it is in df, its score, its label,
                # and whether the model calls it bad (score >= cut-off)
                scores_df = pd.DataFrame({
                    "row": test_rows.index,           # row number in df
                    "score": anomaly_scores,
                    "y_true": y_test,
                    "flagged": anomaly_scores >= best_threshold,
                })
                scores_path = SCORES_DIR / f"scores_{mode}_{sensor}.pkl"
                scores_df.to_pickle(scores_path)
                print("Scores saved to:", scores_path)

                results[-1]["best_F1"] = f1[best]
                results[-1]["cut_off"] = best_threshold

    print("\nIsolation Forest training complete!")

    # ==========================================================
    # STEP 6: Compare all models
    # ==========================================================
    results_df = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\n========== PR-AUC SUMMARY ==========")
    print(results_df.pivot(index="sensor", columns="mode", values="PR_AUC"))

    # ==========================================================
    # STEP 7: Plot the PR curves (left: supervised, right: unsupervised)
    # ==========================================================
    colors = {
        "temperature": "tab:red",
        "conductivity": "tab:blue",
        "pressure": "tab:green",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, mode in zip(axes, modes):
        for sensor in sensors:
            if (mode, sensor) not in curves:
                continue

            y_test, anomaly_scores, pr_auc = curves[(mode, sensor)]
            precision, recall, _ = precision_recall_curve(y_test, anomaly_scores)

            ax.plot(recall, precision, color=colors[sensor],
                    label=f"{sensor.capitalize()} (PR-AUC = {pr_auc:.3f})")

            # Random baseline = share of bad rows
            baseline = y_test.mean()
            ax.axhline(y=baseline, color=colors[sensor], linestyle="--", alpha=0.6,
                       label=f"{sensor.capitalize()} random ({baseline:.3f})")

        ax.set_xlabel("Recall")
        ax.set_title(f"{mode.capitalize()} individual Isolation Forests")
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Precision")
    plt.tight_layout()
    plt.savefig("pr_curves.png" , dpi=150)
    plt.close(fig)
    print("Plot saved as pr_curves.png")
    plt.show()