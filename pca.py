import os
import glob
import argparse

import h5py
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.decomposition import IncrementalPCA

p = argparse.ArgumentParser()
p.add_argument("--n_components", type=int, required=True)
p.add_argument("--batch_size", type=int, required=True)
p.add_argument("--data_dir", required=True)
p.add_argument("--out_path", required=True)
args = p.parse_args()

N_COMPONENTS = args.n_components
BATCH_SIZE = args.batch_size
DATA_DIR = args.data_dir
OUT_PATH = args.out_path
recording_files = glob.glob(os.path.join(DATA_DIR, '*.hf5'))

print(f"Found: {len(recording_files)} recordings. Starting analysis...")

def get_batches(recording_file):
    with h5py.File(recording_file, "r") as f:
        T = f['data'].shape[0]
        for i in range(0, T, BATCH_SIZE):
            batch = f['data'][i : i + BATCH_SIZE, :]
            batch = np.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)
            yield batch


buffer, buffer_size = [], 0
first_batch_done = False
ipca = IncrementalPCA(n_components=N_COMPONENTS, batch_size=BATCH_SIZE)

for recording_file in tqdm(recording_files):
    for batch in get_batches(recording_file):
        if first_batch_done:
            ipca.partial_fit(batch)
        else:
            buffer.append(batch)
            buffer_size += batch.shape[0]
            if buffer_size >= N_COMPONENTS:
                batch = np.concat(buffer, axis=0)
                buffer.clear()
                ipca.partial_fit(batch)
                first_batch_done = True

cumulative_exp_var = np.cumsum(ipca.explained_variance_ratio_)
print(f"n_components: {N_COMPONENTS}\t explained variance: {cumulative_exp_var[-1]}")

plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(cumulative_exp_var) + 1), cumulative_exp_var, marker='o')
plt.xlabel("Number of components")
plt.ylabel("Explained variance")
plt.ylim(0, 1)
plt.title(f"Explained variance ({len(cumulative_exp_var)} components)")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150)
plt.close()