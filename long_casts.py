import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # works on phy-1 too (no screen) → saves to a file
import matplotlib.pyplot as plt
from step1b_labels import CACHE_FILE

df = pd.read_pickle(CACHE_FILE)


rows_per_cast = df.groupby("file").size().sort_values(ascending=False)


print("10 longest casts:")
print(rows_per_cast.head(10))              # file name + number of rows

print("\nCasts with more than 5000 rows:", (rows_per_cast > 5000).sum(),
      "of", len(rows_per_cast))

# ---- 2. Look at the single longest cast ----
longest = rows_per_cast.index[0]           # name of the longest cast
d = df[df["file"] == longest].sort_values("scan")

print("\nLongest cast:", longest)
print("Rows:", len(d))
print("Scan numbers from", d["scan"].min(), "to", d["scan"].max())
print("Repeated scan numbers:", d["scan"].duplicated().sum())   # > 0 means two casts merged
print("Pressure from %.1f to %.1f dbar" % (d["pressure"].min(), d["pressure"].max()))

# ---- 3. Draw it: pressure over the scans ----
plt.figure(figsize=(10, 4))
plt.plot(range(len(d)), d["pressure"].values, linewidth=0.8)
plt.gca().invert_yaxis()                   # deeper = lower on the plot, like a real profile
plt.xlabel("Row number inside the cast")
plt.ylabel("Pressure (dbar)")
plt.title(f"Longest cast: {longest} ({len(d)} rows)")
plt.tight_layout()
plt.savefig("longest_cast.png", dpi=150)
print("\nSaved longest_cast.png")