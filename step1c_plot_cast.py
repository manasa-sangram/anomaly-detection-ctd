# step1c_plot_cast.py
# Goal: SEE one cast and where its .idx "bad" scans are.
#   Plot 1: each sensor over time (scan number), bad scans shaded red
#   Plot 2: depth profiles (sensor vs pressure), bad scans as red crosses
# Needs ctd_labelled.pkl, which step1b_labels.py creates.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from visualize_data import sensor_cols   # same sensor list as everywhere else

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
CACHE_FILE = Path("ctd_labelled.pkl")
TEST_CAST = "EMB295_001-01_CTD_0001.cnv"         # same exact name as in step1b
PLOT_DIR = Path("plots")             # images are saved here
PLOT_DIR.mkdir(exist_ok=True)        # create the folder if it doesn't exist

# Colours: blue for the measurements, red only for "bad".
LINE_COLOR = "#257de0"
BAD_COLOR = "#dc3c3d"

# Units for the axis labels (names as ctdam uses them).
UNITS = {"pressure": "dbar", "temperature": "°C", "conductivity": "mS/cm"}

# ------------------------------------------------------------
# 1. Load the labelled table and pick the test cast
# ------------------------------------------------------------
df = pd.read_pickle(CACHE_FILE)
df_cast = df[df["file"] == TEST_CAST].sort_values("scan")

if df_cast.empty:
    print(f"'{TEST_CAST}' not found. Check the exact file name.")
    raise SystemExit

X = df_cast[sensor_cols].to_numpy(dtype=np.float32)   # (n_scans, n_sensors)
y = df_cast["y_true"].to_numpy()                       # (n_scans,) 0/1
scans = np.arange(len(y))                              # 0, 1, 2, ... for the x-axis

# ------------------------------------------------------------
# 2. Find continuous blocks of bad scans (same idea as step1b)
# ------------------------------------------------------------
def find_bad_blocks(y):
    """Returns a list of (start, end) scan positions of each bad block."""
    bad = np.where(y == 1)[0]
    if len(bad) == 0:
        return []
    gaps = np.where(np.diff(bad) > 1)[0]          # where one block ends
    starts = np.r_[bad[0], bad[gaps + 1]]
    ends = np.r_[bad[gaps], bad[-1]]
    return list(zip(starts, ends))

blocks = find_bad_blocks(y)
print("Bad blocks (start, end):", blocks)

# ------------------------------------------------------------
# PLOT 1: each sensor over time, bad scans shaded
# ------------------------------------------------------------
# One panel per sensor, stacked. sharex=True -> all panels use the same
# scan axis, so a red block lines up across all three sensors.
fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(12, 8), sharex=True)

for i, (ax, name) in enumerate(zip(axes, sensor_cols)):
    # The measurements as a thin blue line
    ax.plot(scans, X[:, i], color=LINE_COLOR, linewidth=1)

    # Shade every bad block in light red.
    # The label is only given once, so the legend shows one entry.
    for j, (s, e) in enumerate(blocks):
        ax.axvspan(s, e + 1, color=BAD_COLOR, alpha=0.2, linewidth=0,
                   label="bad (.idx delete)" if j == 0 else None)

    ax.set_ylabel(f"{name} [{UNITS.get(name, '')}]")
    ax.grid(alpha=0.3)

axes[0].set_title(f"{TEST_CAST}: sensors over time, .idx bad scans shaded")
axes[-1].set_xlabel("scan number (24 scans = 1 second)")
if blocks:
    axes[0].legend(loc="upper right")

fig.tight_layout()
fig.savefig(PLOT_DIR / "step1c_sensors_over_time.png", dpi=150)

# ------------------------------------------------------------
# PLOT 2: depth profiles (sensor vs pressure)
# ------------------------------------------------------------
# Oceanographers draw CTD data with depth going DOWN the y-axis.
# Pressure in dbar is roughly the depth in metres.
p_col = sensor_cols.index("pressure")
other_sensors = [name for name in sensor_cols if name != "pressure"]

good = (y == 0)
bad = (y == 1)

# squeeze=False -> axes2 is always a 2D grid, even with only 1 panel.
fig2, axes2 = plt.subplots(1, len(other_sensors), figsize=(10, 6),
                           sharey=True, squeeze=False)
axes2 = axes2[0]   # take the single row of panels

for ax, name in zip(axes2, other_sensors):
    col = sensor_cols.index(name)
    # Good scans: small blue dots. Bad scans: red crosses.
    # Different SHAPE as well as colour, so it's readable without colour too.
    ax.plot(X[good, col], X[good, p_col], ".", color=LINE_COLOR,
            markersize=4, label="good")
    ax.plot(X[bad, col], X[bad, p_col], "x", color=BAD_COLOR,
            markersize=6, label="bad (.idx delete)")
    ax.set_xlabel(f"{name} [{UNITS.get(name, '')}]")
    ax.grid(alpha=0.3)

axes2[0].set_ylabel("pressure [dbar]  (≈ depth in m)")
axes2[0].invert_yaxis()          # surface at the top (applies to all panels)
axes2[0].legend(loc="lower left")
fig2.suptitle(f"{TEST_CAST}: depth profiles, good vs .idx bad scans")

fig2.tight_layout()
fig2.savefig(PLOT_DIR / "step1c_depth_profiles.png", dpi=150)

print("Saved plots to", PLOT_DIR.resolve())
plt.show()   # open both plot windows