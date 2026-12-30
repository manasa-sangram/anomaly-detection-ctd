from pathlib import Path
import numpy as np
from ctdam import parse
from visualize_data import dataframe_access

DATA_DIR = Path(r"/home/manasa/Desktop/anomaly-detection-ctd/CTD_DATA_CORRECT")

if __name__ =="__main__":
    df =dataframe_access()
    print("Dataframe loaded")

    CAST_FILE = Path("/home/manasa/Desktop/anomaly-detection-ctd/CTD_DATA_CORRECT/EMB323/cnv/EMB323_002-01_CTD_0002.cnv")


    ds = parse(CAST_FILE)
    

    print(ds)


    SENSORS = ["pressure" , "temperature" ,"conductivity" , "oxygen"]
    missing =[name for name in SENSORS if name not in ds]

    if missing:
        print("This sensor is missing" , missing)
        raise SystemExit


    columns = []        # list of 1D arrays, each of length n_scans
    column_names = []   

    # sensor values only: skip scan, file and every QC flag column
    feature_cols =[ c for c in df.columns
                    if c not in ("scan" , "file") and not c.endswith("_qc")]

    
    print("Feature columns" , feature_cols)

    casts =[]

    for file_name , cast_df in df.groupby("file"):
        casts.append(cast_df[feature_cols].to_numpy(np.float32))
    

    n_casts =len(casts)
    max_scans = max(len(c) for c in casts)
    n_sensors = len(feature_cols)

    data_3d = np.full((n_casts, max_scans, n_sensors), np.nan, dtype=np.float32)
    for i, g in enumerate(casts):
        data_3d[i, :len(g), :] = g

  

    for name in SENSORS:
        var = ds[name]
        print(f"{name:13s} , dims = {var.dims} shape = {var.shape}")

        if "sensor" in var.dims:
        # one column per physical sensor: primary, secondary
            for which in var["sensor"].values:
                columns.append(var.sel(sensor=which).values)
                column_names.append(f"{name}_{which}")
        else:
        # pressure: only one sensor
            columns.append(var.values)
            column_names.append(name)

# Put all the 1D arrays side by side as columns:
#   shape (n_scans, 7)  -> each ROW is one scan, each COLUMN one sensor
    cast_2d = np.stack(columns , axis =1).astype(np.float32)
    print("\nColumns:", column_names)


# TS2Vec wants a 3D array (n_casts, n_scans, n_sensors).
# We have only 1 cast, so we add an extra axis in front:
#   (n_scans, 7) -> (1, n_scans, 7)
    cast_3d = cast_2d[np.newaxis, :, :]

   

    print("---------2d data-------" , cast_2d )
    print("\n2D shape (scans, sensors):       ", cast_2d.shape)
    print("FEATURE COLUMNS:", feature_cols)
    print("----3D data------------" , cast_3d)
    print("3D shape (casts, scans, sensors):", data_3d.shape)

    nan_per_sensor = np.isnan(cast_2d).sum(axis=0)           # count NaNs per column
    rows_ignored = np.isnan(cast_2d).any(axis=1).sum()    # scans with >= 1 NaN


    for name, count in zip(column_names, nan_per_sensor):
        print(f"NaNs in {name:24s}: {count}")
    print(f"Scans TS2Vec would ignore: {rows_ignored} of {cast_2d.shape[0]}")

# look at the first rows ----
    print("\nFirst 5 scans (columns in the order printed above):")
    print(cast_2d[:5])
    print("\n 3d data first 5 scans:")
    print(cast_3d[:5])

    print(list(ds.data_vars))         
    print(ds["oxygen"].dims)