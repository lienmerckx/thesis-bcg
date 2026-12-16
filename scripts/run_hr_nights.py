"""Run (or load from the cache) every HR night of a subject group; log the nights that fail.
Usage:  python scripts/run_hr_nights.py --subjects tuning [--quick] [--jobs 2]"""
import argparse, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the thesis-bcg folder
from joblib import Parallel, delayed
import config as cfg
from bcg_io import night_pools, quick_nights
from pipeline import night_windows

p = argparse.ArgumentParser()
p.add_argument("--subjects", choices=["tuning", "test", "all"], default="tuning")
p.add_argument("--quick", action="store_true", help="only 3-4 nights (QUICK_NIGHTS in config.py)")
p.add_argument("--jobs", type=int, default=2)
a = p.parse_args()

subjects = {"tuning": cfg.TUNE_SUBJECTS, "test": cfg.TEST_SUBJECTS,
            "all": cfg.TUNE_SUBJECTS + cfg.TEST_SUBJECTS}[a.subjects]
hr_pool, _ = night_pools()
nights = [(s, d) for s, d in zip(hr_pool.subject_key, hr_pool.date_key) if s in subjects]
if a.quick:
    nights = [n for n in quick_nights(hr_pool, cfg.TUNE_SUBJECTS) if n in nights]
print(f"{len(nights)} HR nights ({a.subjects}{', quick' if a.quick else ''}); cached nights are skipped", flush=True)

def run_one(s, d):
    try:
        night_windows(s, d)
        return None
    except Exception:
        return (s, d, traceback.format_exc(limit=3))

failed = [f for f in Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_one)(s, d) for s, d in nights) if f]
(cfg.RESULTS_DIR / f"failed_hr_{a.subjects}.log").write_text("\n\n".join(f"s{s} {d}\n{tb}" for s, d, tb in failed))
print(f"{len(nights) - len(failed)} of {len(nights)} nights done, {len(failed)} failed")
for s, d, tb in failed:
    print(f"\ns{s} {d}:\n{tb}")
sys.exit(1 if failed else 0)
