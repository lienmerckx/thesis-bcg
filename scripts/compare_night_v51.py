"""Compare one night of the new code with the v51 results in Cache/hr_results_midterm.
Usage:  python scripts/compare_night_v51.py              (first tuning night)
        python scripts/compare_night_v51.py 01 20231104  (a night you choose)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the thesis-bcg folder
import numpy as np, pandas as pd
import config as cfg
from bcg_io import night_pools, quick_nights
from pipeline import night_windows

hr_pool, _ = night_pools()
s, d = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else quick_nights(hr_pool, cfg.TUNE_SUBJECTS)[0]
files = sorted(cfg.V51_RESULTS_DIR.glob(f"nights_*/{s}_{d}_windows.csv"))
if not files:
    sys.exit(f"No v51 result for s{s} {d} in {cfg.V51_RESULTS_DIR}")
new, _ = night_windows(s, d)
print(f"Night s{s} {d}: new code against every v51 run that has this night")
for f in files:
    old = pd.read_csv(f, dtype={"subject": str, "date": str})
    res = {c: np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), equal_nan=True)
           for c in ("hil_hr", "bru_hr", "pk_hr", "reference_hr_bpm")}
    print(f"  {f.parent.name}: " + ", ".join(f"{c} {'same' if ok else 'DIFFERENT'}" for c, ok in res.items()))
print("Your step-1 run (with fix 1.4) should show 'same' everywhere; older runs differ in reference_hr_bpm.")