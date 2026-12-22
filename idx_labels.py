# idx_labels.py
# --------------------------------------------------------------

#   A delete range in the .idx file is BAD only if it names
#   temperature, conductivity, pressure or oxygen (or "flag").
#   Other sensors (wetCDOM, par, ...) do NOT make it bad.
#

#   primary sensor   -> names with a 0:  t090C, c0mS/cm, sbeox0ML/L
#   secondary sensor -> names with a 1:  t190C, c1mS/cm, sbeox1ML/L
#   pressure (prDM) has only one sensor -> we count it as primary
# --------------------------------------------------------------

from pathlib import Path
import numpy as np

from visualize_data import read_idx_ranges  



PRIMARY_NAMES = ("t0", "c0",  "sbox0", "pr")
SECONDARY_NAMES = ("t1", "c1", "sbox1")


COUNT_FLAG_AS_BAD = True


def check_range(names):
    """
    Look at the names of ONE delete range.
    Example: ["t090C", "c0mS/cm", "sal00"]  ->  primary_bad=True, secondary_bad=False

    Returns three True/False values: primary_bad, secondary_bad, flag_bad
    """
    primary_bad = False
    secondary_bad = False
    flag_bad = False

    for name in names:
        name = name.lower()                     
        if name == "flag":
            flag_bad = True
        elif name.startswith(PRIMARY_NAMES):    
            primary_bad = True
        elif name.startswith(SECONDARY_NAMES):  
            secondary_bad = True
        

    return primary_bad, secondary_bad, flag_bad


def find_cast_name(idx_path):
    
    with open(idx_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "cnvdatafile" in line:
                full_path = line.split("=")[1].strip()
                return full_path.split("\\")[-1]    # cut at the Windows "\"
    return None                                     # no such line found


def add_new_idx_labels(df, idx_dir):
    """
    df      : the big table from dataframe_access()
    idx_dir : the folder with the .idx files (normally DATA_DIR)

    Adds 4 new columns:
        y_true             1 = bad (primary OR secondary OR flag), 0 = good
        y_primary          1 = a primary sensor was bad
        y_secondary        1 = a secondary sensor was bad
        outlier_parameters the names written in the .idx file for that row
    """
    # Step A: sort the table, so each cast sits together in scan order (0, 1, 2, ...)
    df = df.sort_values(["file", "scan"]).reset_index(drop=True)

    # Step B: empty label columns (everything starts as good = 0)
    y_true = np.zeros(len(df), dtype=int)
    y_primary = np.zeros(len(df), dtype=int)
    y_secondary = np.zeros(len(df), dtype=int)
    outlier_parameters = np.full(len(df), "", dtype=object)

    # Step C: for every cast, remember on which row it starts and how many rows it has
    first_row = {}
    n_rows = {}
    for cast_name, rows in df.groupby("file").groups.items():
        first_row[cast_name] = rows[0]
        n_rows[cast_name] = len(rows)

    # Step D: go through all .idx files
    for idx_path in Path(idx_dir).rglob("*.idx"):
        cast_name = find_cast_name(idx_path)
        if cast_name not in first_row:
            continue                    # this cast was not loaded -> skip it

        start_of_cast = first_row[cast_name]

        for r in read_idx_ranges(idx_path):
            primary_bad, secondary_bad, flag_bad = check_range(r["outlier_parameters"])

            # .idx counts from 1, your scan column counts from 0
            # -> .idx row "start" is scan start-1
            first = start_of_cast + r["start"] - 1
            last = start_of_cast + min(r["end"], n_rows[cast_name])   # never go past the cast

            if primary_bad:
                y_primary[first:last] = 1
            if secondary_bad:
                y_secondary[first:last] = 1
            if primary_bad or secondary_bad or (flag_bad and COUNT_FLAG_AS_BAD):
                y_true[first:last] = 1

            outlier_parameters[first:last] = " ".join(r["outlier_parameters"])

    # Step E: put the new columns into the table
    df["y_true"] = y_true
    df["y_primary"] = y_primary
    df["y_secondary"] = y_secondary
    df["outlier_parameters"] = outlier_parameters

    #print("-------------dataframe parameters" , df.groupby("EMB323_002-01_CTD_0002.cnv"))
    #print("COLUMNS NEEWW !!!" , y_primary ,y_secondary ,outlier_parameters   )
    return df