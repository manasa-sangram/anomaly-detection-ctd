"""
classify_model_flags.py
=======================
Run this AFTER individual_models.py (it needs the files in "model_scores").

Goal: the Isolation Forest points at rows and says "this is bad!".
We split those rows into two boxes:

    caught       = model says bad, human label says bad   (y_true = 1)
    false_alarm  = model says bad, human label says good  (y_true = 0)

Then for every flagged row we ask detective questions:

    1. ship_heave   -> did the CTD go the wrong way? (Sea-Bird: ship heave / loops)
    2. qartod_spike -> is the value far from its two neighbours? (QARTOD spike test)
    3. rare_value   -> is the value just very unusual? (real but rare water)
    4. unexplained  -> none of the above

The first "yes" (in this order) becomes the main type.

Output (folder "plots_model_flags"):
    flag_types_<mode>.csv          -> the summary table
    1_flag_types_<mode>.png        -> bar chart: caught vs false alarm, per type
    examples_<mode>_<sensor>.png   -> example false alarms per type, to check by eye
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from visualize_data import dataframe_access


# ==========================================================
# SETTINGS
# ==========================================================
SCORES_DIR = Path(__file__).parent / "model_scores"
PLOT_DIR = Path(__file__).parent / "plots_model_flags"

MODE = "supervised"                     # or "unsupervised"
SENSORS = ["temperature", "conductivity", "pressure"]

# --- Ship heave (Sea-Bird) ---
# On the way DOWN: CTD is more than 1 dbar shallower than the deepest point so far.
# On the way UP:   CTD is more than 1 dbar deeper than the shallowest point so far.
HEAVE_DBAR = 1.0

# --- QARTOD spike test ---
# QARTOD allows "dynamic" limits. We set them from the GOOD rows of the
# TRAINING casts: a jump bigger than 99.9% of normal jumps = suspect,
# bigger than 99.99% = fail.
QARTOD_SENSORS = ["temperature", "conductivity"]   # QARTOD is a T&S manual
SUSPECT_PERCENTILE = 99.9
FAIL_PERCENTILE = 99.99

# --- Rare value ---
# Value outside the middle 98% of good training values = "rare value"
RARE_LOW_PERCENTILE = 1
RARE_HIGH_PERCENTILE = 99

TYPE_ORDER = ["ship_heave", "qartod_spike", "rare_value", "unexplained"]
COLORS = {
    "ship_heave": "tab:blue",
    "qartod_spike": "tab:orange",
    "rare_value": "gold",
    "unexplained": "tab:green",
}

WINDOW = 300        # rows shown left/right of an example
N_EXAMPLES = 3      # examples per type in the example plots


if __name__ == "__main__":

    PLOT_DIR.mkdir(exist_ok=True)

    # ==========================================================
    # STEP 1: Load the data
    # ==========================================================
    df = dataframe_access()
    print("\nDataframe loaded:", df.shape)

    # cast_groups = { "cast file": row numbers of that cast in df }
    cast_groups = df.groupby("file", sort=False).groups

    # ==========================================================
    # STEP 2: Ship heave check for EVERY row (uses pressure)
    # ==========================================================
    # Ship heave moves the whole CTD, so it can disturb ALL sensors.
    # That's why we check it with pressure, even for the temperature model.
    df["ship_heave"] = False

    for cast_file, indices in cast_groups.items():
        p = df.loc[indices, "pressure"].to_numpy()
        if np.isnan(p).all():
            continue

        deepest = int(np.nanargmax(p))                    # bottom of the cast
        dive_start = int(np.nanargmin(p[:deepest + 1]))   # real dive starts here (after soak)
        heave = np.zeros(len(p), dtype=bool)

        # Way DOWN: how far above the deepest point so far?
        down = p[dive_start:deepest + 1]
        went_back_up = np.fmax.accumulate(down) - down
        heave[dive_start:deepest + 1] = went_back_up > HEAVE_DBAR

        # Way UP: how far below the shallowest point so far?
        up = p[deepest:]
        went_back_down = up - np.fmin.accumulate(up)
        heave[deepest:] |= went_back_down > HEAVE_DBAR

        df.loc[indices, "ship_heave"] = heave

    print("Rows with ship heave (all data):", int(df["ship_heave"].sum()))

    # ==========================================================
    # STEP 3: QARTOD spike measure for EVERY row
    # ==========================================================
    # QARTOD: compare a value with the AVERAGE of its two neighbours.
    #   spike_size = | value - (previous + next) / 2 |
    # .shift() inside groupby("file") -> neighbours never jump to another cast
    for sensor in QARTOD_SENSORS:
        by_cast = df.groupby("file", sort=False)[sensor]
        previous = by_cast.shift(1)
        next_ = by_cast.shift(-1)
        df[f"spike_size_{sensor}"] = (df[sensor] - (previous + next_) / 2).abs()

    # ==========================================================
    # STEP 4: Classify the flagged rows, one sensor at a time
    # ==========================================================
    all_tables = []        # summary rows for every sensor
    flagged_per_sensor = {}
    human_bad_rows = {}    # rows the human marked bad, per sensor (for the plots)

    for sensor in SENSORS:
        scores_path = SCORES_DIR / f"scores_{MODE}_{sensor}.pkl"
        if not scores_path.exists():
            print(f"\nNo scores for {sensor} -> run individual_models.py first")
            continue

        scores = pd.read_pickle(scores_path)
        print(f"\n========== {MODE.upper()} - {sensor.upper()} ==========")
        print("Test rows:", len(scores), "| flagged by model:", int(scores["flagged"].sum()))

        # ---- 4a. Limits from the TRAINING casts (not the test casts) ----
        # We use ALL rows of the training casts. (A few of them are bad, but
        # with ~86% good rows the percentiles barely move.)
        test_files = df.loc[scores["row"], "file"].unique()
        train_rows = df[~df["file"].isin(test_files)]
        values = train_rows[sensor].dropna()
        rare_low = np.percentile(values, RARE_LOW_PERCENTILE)
        rare_high = np.percentile(values, RARE_HIGH_PERCENTILE)
        print(f"Rare value limits: below {rare_low:.3f} or above {rare_high:.3f}")

        if sensor in QARTOD_SENSORS:
            sizes = train_rows[f"spike_size_{sensor}"].dropna()
            suspect_limit = np.percentile(sizes, SUSPECT_PERCENTILE)
            fail_limit = np.percentile(sizes, FAIL_PERCENTILE)
            print(f"QARTOD limits: suspect > {suspect_limit:.4f}, fail > {fail_limit:.4f}")

        # ---- 4b. Take only the rows the model calls bad ----
        flagged = scores[scores["flagged"]].copy()
        flagged["box"] = np.where(flagged["y_true"] == 1, "caught", "false_alarm")

        # bring in the data we need for the detective questions
        flagged["file"] = df.loc[flagged["row"], "file"].to_numpy()
        flagged["value"] = df.loc[flagged["row"], sensor].to_numpy()
        flagged["ship_heave"] = df.loc[flagged["row"], "ship_heave"].to_numpy()

        # QARTOD flag: 1 = pass, 3 = suspect, 4 = fail (QARTOD's own numbers)
        flagged["qartod_flag"] = 1
        if sensor in QARTOD_SENSORS:
            size = df.loc[flagged["row"], f"spike_size_{sensor}"].to_numpy()
            flagged.loc[size > suspect_limit, "qartod_flag"] = 3
            flagged.loc[size > fail_limit, "qartod_flag"] = 4

        flagged["rare_value"] = (flagged["value"] < rare_low) | (flagged["value"] > rare_high)

        # ---- 4c. Main type: first "yes" wins ----
        flagged["type"] = "unexplained"
        flagged.loc[flagged["rare_value"], "type"] = "rare_value"
        flagged.loc[flagged["qartod_flag"] >= 3, "type"] = "qartod_spike"
        flagged.loc[flagged["ship_heave"], "type"] = "ship_heave"
        # (written in REVERSE order, so ship_heave overwrites the others = first priority)

        # ---- 4d. Count ----
        table = (flagged.groupby(["box", "type"]).size()
                 .unstack("type", fill_value=0)
                 .reindex(columns=TYPE_ORDER, fill_value=0))
        table["total"] = table.sum(axis=1)
        print(table.to_string())

        table = table.reset_index()
        table.insert(0, "sensor", sensor)
        all_tables.append(table)
        flagged_per_sensor[sensor] = flagged
        human_bad_rows[sensor] = set(scores.loc[scores["y_true"] == 1, "row"])

    if not all_tables:
        raise SystemExit("Nothing to classify.")

    summary = pd.concat(all_tables, ignore_index=True)
    summary.to_csv(PLOT_DIR / f"flag_types_{MODE}.csv", index=False)

    # ==========================================================
    # STEP 5: Bar chart - caught vs false alarm, split by type
    # ==========================================================
    sensors_done = list(flagged_per_sensor.keys())
    fig, axes = plt.subplots(1, len(sensors_done), figsize=(6 * len(sensors_done), 5),
                             squeeze=False)

    for ax, sensor in zip(axes[0], sensors_done):
        part = summary[summary["sensor"] == sensor].set_index("box")
        part = part.reindex(["caught", "false_alarm"], fill_value=0)

        bottom = np.zeros(len(part))
        for t in TYPE_ORDER:
            ax.bar(part.index, part[t], bottom=bottom, color=COLORS[t], label=t)
            bottom += part[t].to_numpy()

        ax.set_title(f"{sensor.capitalize()} ({MODE})")
        ax.set_ylabel("Rows flagged by the model")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("What are the rows the model calls bad?")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"1_flag_types_{MODE}.png", dpi=150)
    plt.close(fig)

    # ==========================================================
    # STEP 6: Example FALSE ALARMS per type (to check by eye)
    # ==========================================================
    # grey line  = the data
    # red x      = rows the HUMAN marked bad
    # colored dot= model false alarms (color = type)
    for sensor, flagged in flagged_per_sensor.items():
        false_alarms = flagged[flagged["box"] == "false_alarm"]

        fig, axes = plt.subplots(len(TYPE_ORDER), N_EXAMPLES,
                                 figsize=(5 * N_EXAMPLES, 3.2 * len(TYPE_ORDER)),
                                 squeeze=False)

        for r, t in enumerate(TYPE_ORDER):
            of_type = false_alarms[false_alarms["type"] == t]
            # pick a few different casts
            casts = pd.Series(of_type["file"].unique())
            casts = casts.sample(min(N_EXAMPLES, len(casts)), random_state=42)

            for c in range(N_EXAMPLES):
                ax = axes[r, c]
                if c >= len(casts):
                    ax.axis("off")
                    continue

                cast_file = casts.iloc[c]
                cast_rows = cast_groups[cast_file]          # row numbers in df
                first_row = cast_rows[0]

                # center the window on the first false alarm of this type in this cast
                center = of_type.loc[of_type["file"] == cast_file, "row"].iloc[0] - first_row
                w_start = max(0, center - WINDOW)
                w_end = min(len(cast_rows), center + WINDOW)

                window = df.loc[cast_rows[w_start:w_end]]
                x = np.arange(w_start, w_end)
                ax.plot(x, window[sensor].to_numpy(), color="lightgrey")

                # rows of this cast in the window that the model flagged as false alarm
                fa = of_type[of_type["file"] == cast_file]
                fa_x = fa["row"].to_numpy() - first_row
                in_win = (fa_x >= w_start) & (fa_x < w_end)
                ax.scatter(fa_x[in_win], fa["value"].to_numpy()[in_win],
                           s=6, color=COLORS[t], label=f"false alarm: {t}")

                # rows the HUMAN marked bad (y_true == 1), whether the model caught them or not
                is_bad = np.array([row in human_bad_rows[sensor] for row in window.index])
                ax.scatter(x[is_bad], window[sensor].to_numpy()[is_bad],
                           s=6, marker="x", color="red", label="human said bad")

                if sensor == "pressure":
                    ax.invert_yaxis()
                ax.set_title(f"{t} | {Path(cast_file).stem}", fontsize=8)
                ax.set_xlabel("Row number")
                ax.set_ylabel(sensor)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=6, markerscale=2)

        fig.suptitle(f"{sensor.capitalize()}: example FALSE ALARMS per type ({MODE})")
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"examples_{MODE}_{sensor}.png", dpi=110)
        plt.close(fig)

    print("\nAll results saved in:", PLOT_DIR)