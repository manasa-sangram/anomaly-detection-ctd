# smoke_test_ts2vec.py
# Goal: check that TS2Vec can train and produce vectors on this computer.


import sys
import numpy as np
import torch

# TS2Vec is not a pip package. It's just a folder of Python files.
# "also look for modules inside ts2vec_repo".
sys.path.append("ts2vec_repo")
from ts2vec import TS2Vec   # the main class, defined in ts2vec_repo/ts2vec.py

# Using the GPU if there is one, otherwise the CPU.

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


# TS2Vec wants a 3D array with shape (n_casts, n_scans, n_sensors):
#   4 casts, 500 scans each, 3 sensors (think: pressure, temperature, conductivity)
fake_casts = np.random.randn(4, 500, 3).astype(np.float32)

# ---- Build the model ----
# input_dims  = 3  -> number of sensors per scan
# output_dims = 16 -> length of each "fingerprint" vector (default is 320; small here = fast)
# batch_size  = 4  -> how many casts it looks at per training step
model = TS2Vec(input_dims=3, output_dims=16, device=device, batch_size=4)

# ---- Train ----
# n_epochs=2 -> go through the fake data only twice (just to see it runs)
# verbose=True -> print the loss after each epoch
loss_log = model.fit(fake_casts, n_epochs=2, verbose=True)

# ---- Encode ----
# Turn every scan into a vector.
fingerprints = model.encode(fake_casts)

print("Input shape :", fake_casts.shape)    # expected: (4, 500, 3)
print("Output shape:", fingerprints.shape)  # expected: (4, 500, 16)