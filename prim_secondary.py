# step1e_primary_vs_secondary.py
# Goal: compare primary vs secondary temperature + conductivity
#       around ONE .idx range, to see if only the primary was bad.

import numpy as np
import matplotlib.pyplot as plt
from ctdam import parse
from visualize_data import get_primary_and_secondary

# ---- Settings: change these ----
CAST_FILE = "/home/manasa/Desktop/anomaly-detection-ctd/CTD_DATA_CORRECT/EMB323/cnv/EMB323_002-01_CTD_0002.cnv"   # the .cnv that belongs to this .idx file
IDX_START, IDX_END = 1156, 1181       # the range, as written in the .idx file
MARGIN = 100                          # extra scans before/after, to see "normal" too

def main():
    ds = parse(CAST_FILE)

    # .idx (starts at 1, end included) -> Python (starts at 0, end excluded)
    bad_start, bad_end = IDX_START - 1, IDX_END

    # The window we plot: the bad range plus MARGIN scans on each side
    n_scans = ds.sizes["scan"]
    lo = max(0, bad_start - MARGIN)
    hi = min(n_scans, bad_end + MARGIN)
    scans = np.arange(lo, hi)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for ax, name in zip(axes, ["temperature", "conductivity"]):
        primary, secondary = get_primary_and_secondary(ds, name)

        ax.plot(scans, primary[lo:hi], color="#257de0", linewidth=1.5, label="primary")
        if secondary is not None:
            # dashed line, so you can tell them apart even without colour
            ax.plot(scans, secondary[lo:hi], color="#f47230", linewidth=1.5,
                    linestyle="--", label="secondary")
        else:
            print(f"{name}: this cast has NO secondary sensor")

        # Shade the .idx bad range
        ax.axvspan(bad_start, bad_end, color="#dc3c3d", alpha=0.15, linewidth=0,
                   label=f".idx bad range {IDX_START}-{IDX_END}")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")

    axes[0].set_title("Primary vs secondary sensor around one .idx range")
    axes[-1].set_xlabel("scan number")
    fig.tight_layout()
    fig.savefig("plots/step1e_primary_vs_secondary.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()