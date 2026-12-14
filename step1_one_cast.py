from pathlib import Path
import numpy as np
from ctdam import parse


CAST_FILE = Path("/home/manasa/Desktop/anomaly-detection-ctd/CTD_DATA_CORRECT/EMB323/cnv/EMB323_002-01_CTD_0002.cnv")


ds = parse(CAST_FILE)

print(ds)


SENSORS = ["pressure" , "temperature" ,"conductivity"]

missing =[name for name in SENSORS if name not in ds]

if missing:
    print("This cast is missing" , missing)
    raise SystemExit

columns = [ds[name].values for name in SENSORS]

# Put the three 1D arrays side by side as columns:
#   shape (n_scans, 3)  -> each ROW is one scan, each COLUMN one sensor
cast_2d = np.stack(columns , axis =1).astype(np.float32)


# TS2Vec wants a 3D array (n_casts, n_scans, n_sensors).
# We have only 1 cast, so we add an extra axis in front:
#   (n_scans, 3) -> (1, n_scans, 3)
cast_3d = cast_2d[np.newaxis, :, :]

print("\n2D shape (scans, sensors):       ", cast_2d.shape)
print("3D shape (casts, scans, sensors):", cast_3d.shape)

nan_per_sensor = np.isnan(cast_2d).sum(axis=0)           # count NaNs per column
rows_ignored = np.isnan(cast_2d).any(axis=1).sum()    # scans with >= 1 NaN


for name, count in zip(SENSORS, nan_per_sensor):
    print(f"NaNs in {name:13s}: {count}")
print(f"Scans TS2Vec would ignore: {rows_ignored} of {cast_2d.shape[0]}")

# look at the first rows ----
print("\nFirst 5 scans (pressure, temperature, conductivity):")
print(cast_2d[:5])

print(list(ds.data_vars))          # prints ALL variable names, nothing hidden
print(ds["oxygen"].dims)