# step3i_check_label_rule.py
#
# GOAL: check our label rule with the real data
#   Rule: both twins deleted -> the CTD was waiting
#         one twin deleted   -> a sensor was broken
#
# TEST 1: a waiting CTD stays at one depth  -> the pressure should hardly change
# TEST 2: a broken twin differs from the other -> the twin score should be high

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # phy-1 has no screen -> save the graph as a file
import matplotlib.pyplot as plt

from step1b_labels import CACHE_FILE, FEATURE_COLS, df_to_cast_arrays
from step3a_anamoly_detection import SPLIT_FILE
from step3d_find_missed_faults import twin_score

STEP = 200     # compare the pressure now with the pressure 200 scans later
GROUPS = ["kept", "both twins", "only primary", "only secondary", "only flag"]


def get_group(y, y_primary, y_secondary):
    """Give one scan its group name. Example: y=1, primary=1, secondary=0 -> 'only primary'"""
    if y_primary == 1 and y_secondary == 1:
        return "both twins"
    if y_primary == 1:
        return "only primary"
    if y_secondary == 1:
        return "only secondary"
    if y == 1:
        return "only flag"
    return "kept"


def draw_bars(ax, names, values, title, ylabel):
    """Draw one bar per group and write the number on top."""
    bars = ax.bar(names, values, color="#2a78d6", width=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.margins(y=0.15)                                   # free space above the bars
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)       # remove two border lines


if __name__ == "__main__":
    # ---- STEP 1: load the data ----
    casts = df_to_cast_arrays(pd.read_pickle(CACHE_FILE), FEATURE_COLS)
    std = np.load(SPLIT_FILE)["std"]

    # One empty list per group. We fill them scan by scan.
    pressure_changes = {group: [] for group in GROUPS}
    twin_scores = {group: [] for group in GROUPS}

    # ---- STEP 2: go through all casts and all scans ----
    for cast in casts.values():
        pressure = cast["X"][:, 0]
        twin = twin_score(cast["X"], std)
        n_scans = len(pressure)

        groups = []
        for i in range(n_scans):
            groups.append(get_group(cast["y"][i], cast["y_primary"][i], cast["y_secondary"][i]))

        for i in range(n_scans):
            group = groups[i]
            twin_scores[group].append(twin[i])

            # Pressure change, only if the scan 200 later belongs to the same group
            # Example: 20.0 now, 20.1 later -> 0.1 (waiting) | 20.0, 28.0 -> 8.0 (moving)
            later = i + STEP
            if later < n_scans and groups[later] == group:
                pressure_changes[group].append(abs(pressure[later] - pressure[i]))

    # ---- STEP 3: take the middle value (median) of every group ----
    # The median ignores a few extreme scans, the average does not.
    print(f"{'group':16s} {'scans':>10s} {'pressure change':>16s} {'twin score':>11s}")
    names, change_medians, twin_medians = [], [], []
    for group in GROUPS:
        if len(twin_scores[group]) == 0:
            print(f"{group:16s} {0:10d}   (no scans)")
            continue
        if len(pressure_changes[group]) > 0:
            change = np.median(pressure_changes[group])
        else:
            change = np.nan                 # the deleted parts are shorter than 200 scans
        twin = np.median(twin_scores[group])
        print(f"{group:16s} {len(twin_scores[group]):10d} {change:16.3f} {twin:11.3f}")
        names.append(group)
        change_medians.append(change)
        twin_medians.append(twin)

    # ---- STEP 4: draw the graph ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 8))
    draw_bars(axes[0], names, change_medians,
              "Test 1: did the CTD move? ('both twins' should be near 0)",
              f"Pressure change\nin {STEP} scans (dbar)")
    draw_bars(axes[1], names, twin_medians,
              "Test 2: do the twins disagree? ('only ...' should be higher than 'kept')",
              "Twin score")
    plt.tight_layout()
    plt.savefig("step3i_label_rule.png", dpi=150)
    print("Saved step3i_label_rule.png")