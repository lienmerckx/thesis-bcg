"""Sweep one setting at a time on the TUNING nights and write Cache/results/tuning_results.csv.
Changes nothing in config.py: copy each decision there by hand.
Usage:  python scripts/run_tuning.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the thesis-bcg folder
import pandas as pd
import config as cfg
from cache import set_setting
from pipeline import night_windows
from evaluate import validation_metrics
from bcg_io import night_pools

SWEEPS = {"HIL_HPS_HARMONICS": [1, 2, 3, 4],
          "PK_PROMINENCE_MAD": [1.0, 1.5, 2.0],          # your candidate values here
          }
METHOD = {"HIL": "hil", "PK": "pk", "BRU": "bru"}          # the start of the setting's name says the method
hr_pool, _ = night_pools()
nights = [(s, d) for s, d in zip(hr_pool.subject_key, hr_pool.date_key) if s in cfg.TUNE_SUBJECTS]
rows = []
for name, values in SWEEPS.items():
    base = getattr(cfg, name)
    for v in values:
        set_setting(name, v)                                    # new key -> its own cache folder
        w = pd.concat([night_windows(s, d)[0] for s, d in nights], ignore_index=True)
        m = validation_metrics(w, METHOD[name.split("_")[0]])
        rows.append({"parameter": name, "value": str(v), "in_config": v == base, **m.to_dict()})
        pd.DataFrame(rows).to_csv(cfg.RESULTS_DIR / "tuning_results.csv", index=False)   # saved after every value
        print(name, v, f"MAE {m.MAE_bpm:.2f}", flush=True)
    set_setting(name, base)