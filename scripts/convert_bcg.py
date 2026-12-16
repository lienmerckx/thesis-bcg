"""Read every BCG and belt CSV once; save the signal as .npy and the metadata as .json in Cache/data_npy.
Files that are already converted are skipped, so you can start it again after a stop."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the thesis-bcg folder
import numpy as np
from config import SLEEP_DATA_DIR, NPY_DIR
from bcg_io import load_sleep_bcg

files = sorted(SLEEP_DATA_DIR.glob("*/BCG/*_BCG.csv")) + sorted(SLEEP_DATA_DIR.glob("*/Reference/resp/*_resp.csv"))
print(f"{len(files)} files; already converted: {sum((NPY_DIR / (f.stem + '.npy')).exists() for f in files)}", flush=True)
for csv_path in files:
    out = NPY_DIR / (csv_path.stem + ".npy")
    if out.exists():
        continue
    x, meta = load_sleep_bcg(csv_path)
    x = np.asarray(x, dtype=float)
    x32 = x.astype(np.float32)
    exact = np.array_equal(x32.astype(float), x, equal_nan=True)
    np.save(out.with_suffix(".tmp.npy"), x32 if exact else x)
    out.with_suffix(".json").write_text(json.dumps(
        {k: meta[k] for k in ("header", "timestamp", "fs", "n_samples", "duration_seconds")}
        | {"float32_exact": bool(exact), "source": csv_path.name}))
    out.with_suffix(".tmp.npy").replace(out)                       # the .npy appears only when complete
    print(f"{csv_path.name}: {len(x)} samples, {'float32' if exact else 'float64 (float32 not exact)'}", flush=True)
print("done")