import csv, json, re, warnings
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal as sp
from scipy import signal, stats
from scipy.signal import butter, sosfiltfilt, find_peaks, welch
from scipy.fft import next_fast_len, rfft, irfft
from scipy.ndimage import uniform_filter1d, maximum_filter1d, binary_dilation, median_filter
from scipy.stats import theilslopes
try:
    from IPython.display import display
except ImportError:          # when run as a script
    display = print
from config import *

from signal_utils import *
from hr_common import *

# HR metrics
def hr_metrics(est, ref, name="method"):
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    e, n = est[ok] - ref[ok], int(ok.sum())
    return pd.Series({
        "windows_evaluated": n,
        "MAE_bpm": np.mean(np.abs(e)) if n else np.nan,
        "RMSE_bpm": np.sqrt(np.mean(e ** 2)) if n else np.nan,
        "Pearson_r": np.corrcoef(est[ok], ref[ok])[0, 1] if n > 2 else np.nan,
        "MAPE_percent": 100 * np.mean(np.abs(e) / ref[ok]) if n else np.nan,
        "bias_bpm": np.mean(e) if n else np.nan,
        "LoA_low_bpm": np.mean(e) - 1.96 * np.std(e, ddof=1) if n > 2 else np.nan,
        "LoA_high_bpm": np.mean(e) + 1.96 * np.std(e, ddof=1) if n > 2 else np.nan,
        "within_5bpm_percent": 100 * np.mean(np.abs(e) <= 5) if n else np.nan,
        "within_10pct_percent": 100 * np.mean(np.abs(e) <= 0.1 * ref[ok]) if n else np.nan,
    }, name=name)

def in_bed_with_reference(result):
    """Coverage denominator: in-bed windows that have a good reference."""
    m = result.reference_hr_bpm.notna()
    return m & ~result.out_of_bed.astype(bool) if "out_of_bed" in result else m

def evaluate(result, est_col, conf_col, name):
    """Metrics on confident windows + coverage (% of IN-BED windows with a good reference that are
    confident). Out-of-bed windows are not counted; artefact windows count as not covered."""
    with_ref = in_bed_with_reference(result)
    inc = with_ref & result[conf_col].astype(bool) & result[est_col].notna() # FIX 1.5: Coverage counts windows only with an estimate
    m = hr_metrics(result.loc[inc, est_col], result.loc[inc, "reference_hr_bpm"], name)
    m["coverage_percent"] = 100 * inc.sum() / max(with_ref.sum(), 1)
    return m

def error_coverage_curve(result, est_col, score_col, thresholds, extra_mask=None):
    """Sweep a confidence threshold: MAE versus coverage. extra_mask = other confidence rules."""
    denom = in_bed_with_reference(result)
    with_ref = denom & result[est_col].notna()
    base = with_ref if extra_mask is None else with_ref & extra_mask
    rows = []
    for th in thresholds:
        inc = base & (result[score_col] >= th)
        e = (result.loc[inc, est_col] - result.loc[inc, "reference_hr_bpm"]).abs()
        rows.append({"threshold": th, "coverage_percent": 100 * inc.sum() / max(denom.sum(), 1),
                     "MAE_bpm": e.mean() if len(e) else np.nan, "windows": int(inc.sum()),
                     "within_5bpm_percent": 100 * (e <= 5).mean() if len(e) else np.nan})
    return pd.DataFrame(rows)

# Window rules and metrics for the all night run
def accept_windows(w, prefix, rule="med", threshold=None):
    """Window-level acceptance with SEPARATE rules: in bed (empty-bed time <= OUT_OF_BED_FRACTION),
    artefact time (clipping + flatline + movement under the chosen rule) <= MAX_ARTEFACT_FRACTION,
    method confident."""
    threshold = QUALITY_SETTINGS["movement_factor"] if threshold is None and rule == "med" else threshold
    threshold = QUALITY_SETTINGS["li_n2"] if threshold is None else threshold
    move = w[f"move_{rule}_{threshold:g}"]
    artefact = w.frac_clip + w.frac_flat + move
    too_much = artefact > MAX_ARTEFACT_FRACTION
    if not USE_QUALITY_CONTROL:
        too_much = pd.Series(False, index=w.index)
    ok = w[f"{prefix}_conf"].astype(bool) & ~w.out_of_bed.astype(bool) & ~too_much
    if prefix == "hil" and HIL_LOCK_CHECK and "pk_hr" in w:     # wrong-rhythm check (Part 3, Section 1.9)
        ok &= ~hilbert_lock_windows(w, ok, accept_windows(w, "pk", rule, threshold))
    return ok


def hilbert_lock_windows(w, hil_ok, pk_ok):
    """Wrong-rhythm flags for all nights in w (Section 1.9), aligned with w.index."""
    flags = pd.Series(False, index=w.index)
    keys = ["subject", "date"] if {"subject", "date"} <= set(w.columns) else None
    groups = w.groupby(keys).groups.items() if keys else [(None, w.index)]
    for _, idx in groups:
        order = w.loc[idx].sort_values("start_seconds").index
        f, _ = lock_flags_night(w.hil_hr[order], hil_ok[order], w.pk_hr[order], pk_ok[order])
        flags.loc[order] = f
    return flags


def summarise(w, prefix, accepted):
    with_ref = w.reference_hr_bpm.notna() & ~w.out_of_bed.astype(bool)     # in-bed windows with reference
    inc = accepted & with_ref & w[f"{prefix}_hr"].notna() # FIX 1.5: Coverage now only counts windows with an estimate
    est, ref = w.loc[inc, f"{prefix}_hr"], w.loc[inc, "reference_hr_bpm"]
    e = est - ref
    return {"MAE_bpm": e.abs().mean() if len(e) else np.nan,
            "RMSE_bpm": np.sqrt((e ** 2).mean()) if len(e) else np.nan,
            "Pearson_r": np.corrcoef(est, ref)[0, 1] if len(e) > 2 else np.nan,
            "coverage_percent": 100 * inc.sum() / max(with_ref.sum(), 1),
            "windows": int(inc.sum()), "within_5bpm_percent": 100 * (e.abs() <= 5).mean() if len(e) else np.nan}

def resp_metrics(est, ref, coverage, name):
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref); e = est[ok] - ref[ok]; n = int(ok.sum())
    return pd.Series({"windows": n, "coverage_percent": coverage,
                      "MAE_rpm": np.mean(np.abs(e)) if n else np.nan, "RMSE_rpm": np.sqrt(np.mean(e ** 2)) if n else np.nan,
                      "Pearson_r": np.corrcoef(est[ok], ref[ok])[0, 1] if n > 2 else np.nan,
                      "bias_rpm": e.mean() if n else np.nan,
                      "LoA_low_rpm": e.mean() - 1.96 * e.std(ddof=1) if n > 2 else np.nan,
                      "LoA_high_rpm": e.mean() + 1.96 * e.std(ddof=1) if n > 2 else np.nan,
                      "within_4rpm_percent": 100 * np.mean(np.abs(e) <= 4) if n else np.nan}, name=name)

def evaluate_resp(res, name):
    denom = res.reference_rr_rpm.notna() & ~res.out_of_bed
    inc = denom & res.confident.astype(bool) & res.rr_rpm.notna() # FIX 1.5: Coverage now only counts windows with an estimate
    return resp_metrics(res.loc[inc, "rr_rpm"], res.loc[inc, "reference_rr_rpm"], 100 * inc.sum() / max(denom.sum(), 1), name)

# Validation metrics 
def validation_metrics(w, key):
    """Pooled metrics over the windows w for method key ('hil' or 'bru')."""
    in_bed = ~w.out_of_bed.astype(bool)
    with_ref = in_bed & w.reference_hr_bpm.notna()
    acc = accept_windows(w, key)
    est = w.loc[acc & with_ref, f"{key}_hr"]
    e = (est - w.loc[est.index, "reference_hr_bpm"]).dropna()
    sd = e.std(ddof=1) if len(e) > 2 else np.nan
    return pd.Series({
        "windows": len(e),
        "MAE_bpm": e.abs().mean(), "RMSE_bpm": np.sqrt((e ** 2).mean()),
        "Pearson_r": np.corrcoef(w.loc[e.index, f"{key}_hr"], w.loc[e.index, "reference_hr_bpm"])[0, 1] if len(e) > 2 else np.nan,
        "bias_bpm": e.mean(),
        "LoA_low_bpm": e.mean() - 1.96 * sd, "LoA_high_bpm": e.mean() + 1.96 * sd,
        "within_5bpm_percent": 100 * (e.abs() <= 5).mean(),
        "coverage_percent_in_bed": 100 * (acc & in_bed).sum() / max(in_bed.sum(), 1)})