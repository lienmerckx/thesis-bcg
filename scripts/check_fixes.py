"""After the run: quick checks of fixes 1.1, 1.2, 1.7 and 1.8, on the TUNING nights only (the test nights stay unseen).
Usage:  python scripts/check_fixes.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the thesis-bcg folder
import pandas as pd
import config as cfg
from cache import set_setting
from pipeline import load_hr_results, load_resp_results, apply_clock_alignment
from evaluate import validation_metrics, evaluate_resp

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
w, s = load_hr_results(cfg.TUNE_SUBJECTS)
if w.empty:
    sys.exit("No HR results yet: run scripts/run_hr_nights.py first")
print(f"\nClock (fix 1.8): {int(s.aligned.sum())} of {len(s)} tuning nights lock on their own clock")

# Fix 1.7: the same windows with and without the rate correction
base = cfg.CORRECT_BCG_RATE
cols = ["windows", "MAE_bpm", "bias_bpm", "within_5bpm_percent", "coverage_percent_in_bed"]
rows = {}
for on in (False, True):
    set_setting("CORRECT_BCG_RATE", on)
    w_on, _ = apply_clock_alignment(w, s)
    for key, name in (("bru", "Fused"), ("hil", "Hilbert"), ("pk", "Peaks")):
        rows[(name, "rate corrected" if on else "as recorded (140 Hz)")] = validation_metrics(w_on, key)[cols]
set_setting("CORRECT_BCG_RATE", base)
print("\nHR on the tuning nights (fix 1.7: does the bias move towards 0 with the correction?)")
print(pd.DataFrame(rows).T.astype(float).round(2))

# Fix 1.2: belt reference, all / regular / irregular breathing
r = load_resp_results(cfg.RESP_TUNE_SUBJECTS)
if r.empty:
    print("\nNo belt results yet: run scripts/run_resp_nights.py first")
else:
    reg = r.regular_breathing if "regular_breathing" in r else pd.Series(pd.NA, index=r.index)
    print("\nRR on the tuning belt nights (fix 1.2)")
    print(pd.DataFrame([evaluate_resp(r, "all in-bed windows"),
                        evaluate_resp(r[reg == True], "regular breathing"),
                        evaluate_resp(r[reg == False], "irregular breathing")]).round(2))