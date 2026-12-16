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
from reference import *

def hr_correlation_lag(beats, result, estimate_col, max_lag=60, step=2.0):
    """Clock check (a): lag that maximises the correlation of estimated and reference HR."""
    starts = result.start_seconds.to_numpy()
    est = result[estimate_col].where(result.confident).to_numpy()
    rows = []
    for lag in np.arange(-max_lag, max_lag + 1, step):
        ref = reference_per_window(beats, starts, lag_seconds=lag)
        ok = np.isfinite(ref) & np.isfinite(est)
        rows.append((lag, np.corrcoef(est[ok], ref[ok])[0, 1] if ok.sum() > 10 else np.nan))
    curve = pd.DataFrame(rows, columns=["lag_seconds", "pearson_r"])
    best = curve.loc[curve.pearson_r.idxmax()] if curve.pearson_r.notna().any() else None
    return (float(best.lag_seconds) if best is not None else 0.0), curve

# BCG polar alignment:
def _beat_train_z(env, env_bad, env_fs, beat_times, s):
    """ Extracts & normalizes envelope
    Builds beat impulse train
    Cross-correlates & converts to robust z-score """
    lo, hi = int((s - ALIGN_MAX_LAG_SECONDS) * env_fs), int((s + ALIGN_SEGMENT_SECONDS + ALIGN_MAX_LAG_SECONDS) * env_fs) # slice the 50 Hz envelope (env) around window start s (padded by ±ALIGN_MAX_LAG_SECONDS))
    e, eb = env[lo:hi].copy(), env_bad[lo:hi] # zero out the bad samples (env_bad)
    e = np.where(eb, 0.0, (e - np.median(e[~eb])) / (np.std(e[~eb]) + 1e-12)) # z-score the valid samples using median and standard deviation
    tb = beat_times[(beat_times >= s) & (beat_times < s + ALIGN_SEGMENT_SECONDS)] # take valid reference beat times (beat_times) inside [s, s + ALIGN_SEGMENT_SECONDS)
    train = np.zeros(int(ALIGN_SEGMENT_SECONDS * env_fs) + 1) # Build beat impulse train
    train[np.round((tb - s) * env_fs).astype(int)] = 1.0 # Places 1.0 at the corresponding sample indices in a pulse train
    xc = sp.fftconvolve(e, train[::-1], mode="valid") # Cross-correlate & convert to robust z-score (run fftconvolve agains reversed pulse train across all lags in [-ALIGN_MAX_LAG_SECONDS, +ALIGN_MAX_LAG_SECONDS])
    return (xc - np.median(xc)) / (1.4826 * np.median(np.abs(xc - np.median(xc))) + 1e-12)

def night_reference_lag(offset, slope, ok, use_own=True):
    """ Returns (0.0, 0.0) if USE_CLOCK_ADAPTATION is False.
    Returns (offset, slope) when ok is True (per-night beat-locked fit succeeded).
    Falls back to (REFERENCE_OFFSET_S, REFERENCE_DRIFT_S_PER_H / 3600) (converting s/h to s/s) when unaligned/insufficient stretches locked."""
    if not USE_CLOCK_ADAPTATION:
        return 0.0, 0.0
    if ok and use_own: # fix 1.8: use_own=False => the tuning fallback clock is used
        return offset, slope
    return REFERENCE_OFFSET_S, REFERENCE_DRIFT_S_PER_H / 3600

def beat_locked_alignment(x, fs, bad_mask, beats):
    """Offset AND drift between the Polar and BCG clocks, WITHOUT using any HR estimate."""
    # 1. BCG envelope (2-15 Hz)
    filtered, bad = bandpass_masked(x, fs, (2.0, 15.0), bad_mask) # bandpasses x
    env = uniform_filter1d(np.abs(sp.hilbert(filtered, N=next_fast_len(len(filtered)))[:len(filtered)]), int(0.1 * fs)) # takes Hilbert magnitude, smooths with a 0.1 * fs filter
    env_fs = 50.0
    env_ds, env_bad = resample_with_mask(env, bad, fs, env_fs) # resamples to 50 Hz

    # 2. Candidate 5-min stretches (every ALIGN_STEP_SECONDS)
    duration = len(x) / fs
    bt = beats.time_seconds[beats.ref_ok].to_numpy()
    starts = []
    for s in np.arange(ALIGN_MAX_LAG_SECONDS + 60, duration - ALIGN_SEGMENT_SECONDS - ALIGN_MAX_LAG_SECONDS, ALIGN_STEP_SECONDS):
        a, b = int(s * env_fs), int((s + ALIGN_SEGMENT_SECONDS) * env_fs)
        if env_bad[a:b].mean() <= 0.2 and np.sum((bt >= s) & (bt < s + ALIGN_SEGMENT_SECONDS)) >= 150: # keeps stretches within bounds with <= 20% bad samples
            starts.append(s)
    empty = pd.DataFrame(columns=["segment_start_s", "segment_mid_s", "lag_s", "residual_lag_s", "peak_z", "locked"])
    if len(starts) < ALIGN_MIN_LOCKED_STRETCHES: #exits early with ok = False if fewer than ALIGN_MIN_LOCKED_STRETCHES exist.
        empty.attrs["drift_curve"] = pd.DataFrame(columns=["drift_s_per_h", "mean_z"])
        return empty, np.nan, np.nan, False

    # 3. Drift grid search
    curve = []
    for d in ALIGN_DRIFT_GRID_S_PER_H:
        zs = [_beat_train_z(env_ds, env_bad, env_fs, bt + d * bt / 3600, s) for s in starts] # stretch beats by d * bt / 3600 per candidate drift
        n = min(len(z) for z in zs)
        curve.append((d, float(np.mean([z[:n] for z in zs], axis=0).max()))) #average z-curves across stretches
    curve = pd.DataFrame(curve, columns=["drift_s_per_h", "mean_z"])
    d0 = float(curve.loc[curve.mean_z.idxmax(), "drift_s_per_h"]) # select drift d0 with the highest mean peak
    bt_d = bt + d0 * bt / 3600

    # 4. Coarse-to-fine lag & waveform coherence per stretch
    pre, post = int(0.4 * fs), int(0.6 * fs)
    rows = []
    for s in starts:
        z = _beat_train_z(env_ds, env_bad, env_fs, bt_d, s)
        lag_axis = np.arange(len(z)) / env_fs - ALIGN_MAX_LAG_SECONDS
        coarse = lag_axis[np.argmax(z)] #find coarse lag from argmax(z)
        tb = bt_d[(bt_d >= s) & (bt_d < s + ALIGN_SEGMENT_SECONDS)]
        best = (coarse, -np.inf, None)
        for d in np.arange(coarse - 0.15, coarse + 0.15 + 1e-9, 1 / fs): # search fine lags within coarse +/- 0.15 s (step 1 / fs) on filtered BCG over [-0.4 s, +0.6 s] beats (>= 50 clean beats),
            idx = np.round((tb + d) * fs).astype(int)
            idx = idx[(idx > pre) & (idx < len(filtered) - post)]
            ep_idx = idx[:, None] + np.arange(-pre, post)[None, :]
            ok = ~bad[ep_idx].any(axis=1)
            if ok.sum() < 50:
                continue
            ep = filtered[ep_idx[ok]]
            m = ep.mean(axis=0)
            coh = np.sum(m ** 2) / np.mean(np.sum((ep - m) ** 2, axis=1)) # pick the lag maximizing coherence
            if coh > best[1]:
                best = (d, coh, (m, ep.std(axis=0), int(ok.sum())))
        if best[2] is None:
            continue
        mid = s + ALIGN_SEGMENT_SECONDS / 2
        rows.append({"segment_start_s": s, "segment_mid_s": mid, "residual_lag_s": best[0], # store total lag at midpoint plus SNR, noise floor, beat stats, and z-curve
                     "lag_s": best[0] + d0 * mid / 3600,
                     "peak_z": float(z.max()), "cardiac_snr_db": 10 * np.log10(best[1]),
                     "noise_floor_db": -10 * np.log10(best[2][2]), "beats": best[2][2],
                     "mean_beat": best[2][0], "sd_beat": best[2][1], "lag_axis": lag_axis, "z_curve": z})
    table = pd.DataFrame(rows)
    table.attrs["drift_curve"] = curve
    if table.empty:
        return table, np.nan, np.nan, False

    # 5. Locking & Theil-Sen line fit
    strong = (table.peak_z >= ALIGN_MIN_PEAK_Z) & (table.residual_lag_s.abs() <= ALIGN_MAX_OFFSET_SECONDS) # flags strong stretches (peak_z >= ALIGN_MIN_PEAK_Z and |residual_lag_s| <= ALIGN_MAX_OFFSET_SECONDS)
    centre = table.residual_lag_s[strong].median() if strong.any() else np.nan # locks those within ALIGN_LOCK_TOLERANCE_S of the strong median
    table["locked"] = strong & ((table.residual_lag_s - centre).abs() < ALIGN_LOCK_TOLERANCE_S)
    good = table[table.locked]
    if len(good) < ALIGN_MIN_LOCKED_STRETCHES or np.ptp(good.segment_mid_s) < ALIGN_MIN_SPAN_SECONDS:
        return table, np.nan, np.nan, False
    slope, offset, lo, hi = theilslopes(good.lag_s, good.segment_mid_s) # fits a Theil-Sen line if >= ALIGN_MIN_LOCKED_STRETCHES or span >= ALIGN_MIN_SPAN_SECONDS
    if (hi-lo) * 3600 > ALIGN_MAX_SLOPE_UNCERTAINTY_S_PER_H: # fix 1.8: slope too uncertain -> fallback
        return table, np.nan, np.nan, False
    return table, float(offset), float(slope), True

def apply_reference_lag(result, beats, offset, slope=0.0):
    """Reference HR per window with a (possibly drifting) lag added to the reference times:
    a beat at Polar time t is placed at BCG time t + offset + slope * t."""
    shifted = beats.copy()
    shifted["time_seconds"] = beats.time_seconds + offset + slope * beats.time_seconds #Shift every beat timestamp via t_shifted = t + offset + slope * t on a copy of beats
    return reference_per_window(shifted, result.start_seconds.to_numpy()) # Call reference_per_window(shifted, result.start_seconds.to_numpy()) to compute reference HR per window on the aligned timeline