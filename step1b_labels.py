# step1b_labels.py
# Goal:
#   1. Load + label ALL casts once (NEW rule: bad only if T / C / P / O2 or flag
#      is named in the .idx range; split into primary / secondary) and save it.
#   2. Cut the big table into one (X, y) pair per cast.
#   3. Inspect the labels of one test cast.

from pathlib import Path
import numpy as np
import pandas as pd

from visualize_data import dataframe_access, sensor_cols , DATA_DIR
from idx_labels import add_new_idx_labels

CACHE_FILE = Path("ctd_labelled_v2.pkl")
TEST_CAST = "EMB323_002-01_CTD_0002.cnv"   

LABEL_COL = "y_true"

label_col = ["pressure" , "temperature" , "conductivity" , "oxygen"]


def df_to_cast_arrays(df, sensor_cols):
    """
    Returns a dictionary:  cast file name -> {"X": ..., "y": ...}
      X : float32 array, shape (n_scans, n_sensors)  -> model input
      y : int array,     shape (n_scans,)            -> 0 = good, 1 = bad
    """
    casts = {}
    for file_name, df_cast in df.groupby("file", sort=False):
        df_cast = df_cast.sort_values("scan")   # time order (labels depend on position)
        X = df_cast[sensor_cols].to_numpy(dtype=np.float32)
        y = df_cast[label_col].to_numpy(dtype=np.int64)
        casts[file_name] = {"X": X, "y": y}
    return casts



def print_blocks(y, X, title):
    """Print the connected blocks of 1s in y, with the pressure (column 0) at start/end."""
    bad = np.where(y == 1)[0]
    print(f"\n{title}: {len(bad)} scans")
    if len(bad) == 0:
        return
    gaps = np.where(np.diff(bad) > 1)[0]
    block_starts = np.r_[bad[0], bad[gaps + 1]]
    block_ends = np.r_[bad[gaps], bad[-1]]
    for s, e in zip(block_starts, block_ends):
        print(f"  scans {s:5d} - {e:5d}  ({e - s + 1:4d} scans)"
              f"  pressure {X[s, 0]:6.2f} -> {X[e, 0]:6.2f} dbar")
 

def main():
    # ---- 1. Load + label once, then save ----
    if CACHE_FILE.exists():
        print("Loading saved table from", CACHE_FILE)
        df = pd.read_pickle(CACHE_FILE)
    else:
        print("First run: loading all casts (this takes a while) ...")
        df = dataframe_access()
        df = add_new_idx_labels(df , DATA_DIR)            # cast_name=None -> label ALL casts
        df.to_pickle(CACHE_FILE)
        print("Saved table to", CACHE_FILE)

    print("Sensor columns used:", sensor_cols)
    print("Total rows:", len(df), "| number of casts:", df["file"].nunique())
    print("Bad rows  -> y_true:", df["y_true"].sum(),
          "| y_primary:", df["y_primary"].sum(),
          "| y_secondary:", df["y_secondary"].sum())

    # ---- 2. Big table -> one (X, y) pair per cast ----
    casts = df_to_cast_arrays(df, sensor_cols)
    print("Number of cast arrays:", len(casts))

    # ---- 3. Inspect one test cast ----
    if TEST_CAST not in casts:
        print(f"'{TEST_CAST}' not found. First 5 names in the table:")
        print(list(casts)[:5])
        return                              # leave main() early

    X = casts[TEST_CAST]["X"]
    y = casts[TEST_CAST]["y"]

    print(f"\nTest cast: {TEST_CAST}")
    print("X shape:", X.shape, "| y shape:", y.shape)
    print("Good scans (0):", (y == 0).sum(), "| Bad scans (1):", (y == 1).sum())

    one = df[df["file"] == TEST_CAST].sort_values("scan")
    yp = one["y_primary"].to_numpy()
    ys = one["y_secondary"].to_numpy()
    print_blocks(y, X, f"Bad blocks ({LABEL_COL})")
    print_blocks(((yp == 1) & (ys == 0)).astype(int), X, "Only PRIMARY sensor bad")
    print_blocks(((ys == 1) & (yp == 0)).astype(int), X, "Only SECONDARY sensor bad")


    
    


# ------------------------------------------------------------
# The guard: only run main() when THIS file is started directly
# (python step1b_labels.py). When a multiprocessing worker
# re-imports this file, __name__ is NOT "__main__", so main()
# is skipped and the worker just does its parsing job.
# ------------------------------------------------------------
if __name__ == "__main__":
    main()