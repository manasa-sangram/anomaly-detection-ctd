"""
anomaly_types.py
================
Goal: look at the BAD rows of ONE sensor (default: pressure) and sort them
into types:

    KNOWN   (blue)  -> surface soak  = bad range at the START of a cast
                    -> cast end      = bad range at the END of a cast
    UNKNOWN (green) -> bad range somewhere in the MIDDLE of a cast

The rule is simply WHERE the bad range sits inside the cast.

This script does NOT train any model. It only reads the labels and makes
pictures, so it runs much faster than individual_models.py.

Output (everything goes into the folder "plots_anomaly_types"):
    1_type_counts.png        -> bar chart: how many bad rows of each type
    2_example_casts.png      -> 6 casts drawn with blue / green colors
    3_unknown_where_and_how_long.png -> where unknown ranges sit + how long they are
    unknown_ranges.csv       -> list of every unknown range (to open in MagicEye)
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from visualize_data import dataframe_access, read_idx_ranges


# ==========================================================
# SETTINGS  
# ==========================================================
DATA_DIR = Path(__file__).parent / "CTD_DATA_CORRECT"   # .cnv + .idx files
PLOT_DIR = Path(__file__).parent / "plots_anomaly_types"  # pictures go here

# Which sensor do we look at?
# The same sensor has TWO names: one in the dataframe, one in the .idx file.
#   pressure      -> "pressure"      and "prDM"
#   temperature   -> "temperature"   and "t090C"
#   conductivity  -> "conductivity"  and "c0mS/cm"
SENSOR_DF = "pressure"
SENSOR_IDX = "prDM"

# How close to the start / end must a bad range be to count as "known"?
# 10 rows = a small safety margin, in case the range starts at row 3 instead of row 1.
EDGE_ROWS = 10

# How many example casts to draw
N_EXAMPLES = 6

# One color per type (known = blue shades, unknown = green)
COLORS = {
    "good":         "lightgrey",
    "surface_soak": "tab:blue",   # known
    "cast_end":     "navy",       # known (darker blue, so you can tell it from soak)
    "unknown":      "tab:green",  # unknown
}


# ==========================================================
# HELPER: decide the type of ONE bad range
# ==========================================================
def get_anomaly_type(start, end, n_rows):
    """
    start, end = row numbers from the .idx file (counting starts at 1)
    n_rows     = how many rows the whole cast has

    We only look at WHERE the bad range is:
      - touches the beginning -> surface soak
      - touches the end       -> cast end
      - anything else         -> unknown
    """
    if start <= EDGE_ROWS:                  # starts in the first few rows
        return "surface_soak"
    if end >= n_rows - EDGE_ROWS:           # ends in the last few rows
        return "cast_end"
    return "unknown"                        # somewhere in the middle


if __name__ == "__main__":

    PLOT_DIR.mkdir(exist_ok=True)           # create the plot folder if missing

    # ==========================================================
    # STEP 1: Load the CTD data (all casts in one table)
    # ==========================================================
    df = dataframe_access()
    print("\nDataframe loaded:", df.shape)

    # ==========================================================
    # STEP 2: Find all .idx files
    # ==========================================================
    # idx_files = { "cast name": path to its .idx file }
    idx_files = {}
    for root, dirs, files in os.walk(DATA_DIR):
        for filename in files:
            if filename.lower().endswith(".idx"):
                idx_path = Path(root) / filename
                idx_files[idx_path.stem] = idx_path

    print("IDX files found:", len(idx_files))

    # ==========================================================
    # STEP 3: Give every row a TYPE
    # ==========================================================
    # Possible values in the new column "anomaly_type":
    #   "no_label"      -> this cast has no .idx file
    #   "good"          -> row is fine (for THIS sensor)
    #   "surface_soak"  -> known, start of cast
    #   "cast_end"      -> known, end of cast
    #   "unknown"       -> bad, but in the middle of the cast
    df["anomaly_type"] = "no_label"

    # cast_groups = { "cast name": row numbers of that cast in df }
    cast_groups = {
        Path(filename).stem: indices
        for filename, indices in df.groupby("file", sort=False).groups.items()
    }

    all_ranges = []          # one entry per bad range -> becomes a table later
    other_sensor_ranges = 0  # bad ranges that are about a DIFFERENT sensor

    for cast_name, idx_path in idx_files.items():
        indices = cast_groups.get(cast_name)
        if indices is None:                  # no matching cast -> skip
            continue

        n_rows = len(indices)
        # Start: every row of this cast is "good"
        labels = np.full(n_rows, "good", dtype=object)

        for item in read_idx_ranges(idx_path):

            # Only ranges that were really deleted
            if item["delete"] != 1:
                continue

            # Only ranges where OUR sensor is listed as bad.
            # (A range that only says "t090C" is a temperature problem,
            #  so for pressure those rows stay "good".)
            if SENSOR_IDX not in item["outlier_parameters"]:
                other_sensor_ranges += 1
                continue

            kind = get_anomaly_type(item["start"], item["end"], n_rows)

            start = max(0, item["start"] - 1)    # .idx counts from 1, Python from 0
            end = min(n_rows, item["end"])
            if start >= end:
                continue

            labels[start:end] = kind

            # Remember this range for the summary table + CSV
            all_ranges.append({
                "cast": cast_name,
                "type": kind,
                "start": item["start"],
                "end": item["end"],
                "length": end - start,
                # where in the cast it starts: 0 = very beginning, 1 = very end
                "position": round(start / n_rows, 3),
                "parameters": ", ".join(item["outlier_parameters"]),
            })

        df.loc[indices, "anomaly_type"] = labels

    ranges_df = pd.DataFrame(all_ranges)
    print(f"\nBad ranges for {SENSOR_IDX}:", len(ranges_df))
    print("Bad ranges skipped (about other sensors only):", other_sensor_ranges)

    # ==========================================================
    # STEP 4: Summary table
    # ==========================================================
    labelled = df[df["anomaly_type"] != "no_label"]       # only casts with labels
    bad_rows = labelled[labelled["anomaly_type"] != "good"]

    type_order = ["surface_soak", "cast_end", "unknown"]

    summary = pd.DataFrame({
        # how many separate bad ranges of each type
        "ranges": ranges_df["type"].value_counts().reindex(type_order, fill_value=0),
        # how many rows of each type
        "rows": bad_rows["anomaly_type"].value_counts().reindex(type_order, fill_value=0),
    })
    summary["% of all rows"] = (summary["rows"] / len(labelled) * 100).round(2)
    summary["% of bad rows"] = (summary["rows"] / max(len(bad_rows), 1) * 100).round(2)
    summary["known?"] = ["yes (blue)", "yes (blue)", "no (green)"]

    print(f"\n========== ANOMALY TYPES FOR {SENSOR_DF.upper()} ==========")
    print(summary.to_string())

    # Save the unknown ranges, longest first, so you can look at them by hand
    unknown_df = ranges_df[ranges_df["type"] == "unknown"]
    unknown_df = unknown_df.sort_values("length", ascending=False)
    csv_path = PLOT_DIR / "unknown_ranges.csv"
    unknown_df.to_csv(csv_path, index=False)
    print("\nUnknown ranges saved to:", csv_path)
    print("Top 10 longest unknown ranges:")
    print(unknown_df.head(10).to_string(index=False))

    # ==========================================================
    # STEP 5: Plot 1 - bar chart of the types
    # ==========================================================
    fig, ax = plt.subplots(figsize=(7, 5))
    bar_colors = [COLORS[t] for t in type_order]
    ax.bar(type_order, summary["rows"], color=bar_colors)

    # write the percentage on top of each bar
    for i, t in enumerate(type_order):
        ax.text(i, summary.loc[t, "rows"], f"{summary.loc[t, '% of bad rows']}%",
                ha="center", va="bottom")

    ax.set_ylabel("Number of bad rows")
    ax.set_title(f"{SENSOR_DF.capitalize()}: known (blue) vs unknown (green) bad rows")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "1_type_counts.png", dpi=150)
    plt.close(fig)

    # ==========================================================
    # STEP 6: Plot 2 - example casts with colors
    # ==========================================================
    # Pick the casts with the MOST unknown rows (most interesting to look at)
    if len(unknown_df) > 0:
        example_casts = (unknown_df.groupby("cast")["length"].sum()
                         .sort_values(ascending=False)
                         .head(N_EXAMPLES).index.tolist())
    else:
        example_casts = list(cast_groups.keys())[:N_EXAMPLES]

    n_cols = 3
    n_plot_rows = int(np.ceil(len(example_casts) / n_cols))
    fig, axes = plt.subplots(n_plot_rows, n_cols,
                             figsize=(16, 5 * n_plot_rows), squeeze=False)
    axes = axes.flatten()

    for ax, cast_name in zip(axes, example_casts):
        cast_df = df.loc[cast_groups[cast_name]]
        row_number = np.arange(len(cast_df))     # 0, 1, 2, ... (= time)
        values = cast_df[SENSOR_DF].to_numpy()
        types = cast_df["anomaly_type"].to_numpy()

        # thin grey line = the whole cast
        ax.plot(row_number, values, color="lightgrey", linewidth=1)

        # colored dots = the bad rows, one color per type
        for t in type_order:
            mask = types == t
            if mask.any():
                ax.scatter(row_number[mask], values[mask], s=4,
                           color=COLORS[t], label=t)

        if SENSOR_DF == "pressure":
            ax.invert_yaxis()       # deeper = lower in the picture, like the sea

        ax.set_title(cast_name, fontsize=9)
        ax.set_xlabel("Row number (time)")
        ax.set_ylabel(SENSOR_DF)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, markerscale=3)

    for ax in axes[len(example_casts):]:    # hide empty boxes
        ax.axis("off")

    fig.suptitle(f"{SENSOR_DF.capitalize()}: blue = known, green = unknown")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "2_example_casts.png", dpi=150)
    plt.close(fig)

    # ==========================================================
    # STEP 7: Plot 3 - WHERE are the unknown ranges, and HOW LONG?
    # ==========================================================
    # Clue for "what are they?":
    #   - many short ranges (1-5 rows)  -> spikes / glitches
    #   - pile-up at position ~0.5      -> happens at the bottom of the cast
    #   - long ranges                   -> something wrong for a while
    if len(unknown_df) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.hist(unknown_df["position"], bins=20, color=COLORS["unknown"])
        ax1.set_xlabel("Position in cast (0 = start, 1 = end)")
        ax1.set_ylabel("Number of unknown ranges")
        ax1.set_title("WHERE do unknown ranges happen?")
        ax1.grid(True, alpha=0.3)

        # log scale on x, because lengths go from 1 row to thousands
        bins = np.logspace(0, np.log10(unknown_df["length"].max() + 1), 25)
        ax2.hist(unknown_df["length"], bins=bins, color=COLORS["unknown"])
        ax2.set_xscale("log")
        ax2.set_xlabel("Length of range (rows, log scale)")
        ax2.set_ylabel("Number of unknown ranges")
        ax2.set_title("HOW LONG are unknown ranges?")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(PLOT_DIR / "3_unknown_where_and_how_long.png", dpi=150)
        plt.close(fig)

    print("\nAll plots saved in:", PLOT_DIR)