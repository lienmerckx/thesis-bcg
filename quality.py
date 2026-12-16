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
from signal_utils import _rolling_sd, _runs_at_least

def verify_empty_bed(x, fs, labels, q=QUALITY_SETTINGS):
    """For every stretch labelled empty bed: is there still breathing on the sensor?
    The raw signal is band-passed to the breathing band (0.08-0.7 Hz) and, per 60 s, the
    highest autocorrelation at a lag of 2-10 s (6-30 breaths/min) is computed. A real empty bed
    gives only sensor noise (low, irregular ACF). A person with a weak signal still breathes
    regularly (high ACF). Narrow-band noise can mimic a little periodicity, so the threshold is
    conservative (0.5) and is checked against the respiration belt in Part 4."""
    rows = []
    empty = labels == 3
    runs = boolean_runs(empty)
    if not runs:
        return pd.DataFrame(columns=["start_seconds", "stop_seconds", "duration_s", "breathing_score", "decision"])
    fs_r = 10.0
    ok = np.isfinite(x)
    centred = np.where(ok, x - np.nanmedian(x), 0.0)
    sos = butter(2, q["breathing_band"], btype="bandpass", fs=fs, output="sos")
    breath = sosfiltfilt(sos, centred)
    ratio = Fraction(fs_r / fs).limit_denominator(200)
    br = sp.resample_poly(breath, ratio.numerator, ratio.denominator)
    lag_lo, lag_hi = int(2 * fs_r), int(10 * fs_r)
    chunk = int(q["breathing_chunk_s"] * fs_r)
    for a, b in runs:
        ra, rb = int(a / fs * fs_r), int(b / fs * fs_r)
        scores = []
        for s in range(ra, max(ra + 1, rb - chunk // 2), chunk):
            seg = br[s:min(rb, s + chunk)]
            if len(seg) < 3 * lag_hi:                    # need >= 30 s to judge breathing
                continue
            acf = masked_acf(seg, np.ones(len(seg), bool), lag_hi)
            scores.append(np.nanmax(acf[lag_lo:lag_hi]))
        score = float(np.median(scores)) if scores else np.nan
        decision = ("weak signal (in bed)" if np.isfinite(score) and score >= q["breathing_min_acf"]
                    else "empty bed" if np.isfinite(score) else "empty bed (too short to verify)")
        rows.append({"start_seconds": a / fs, "stop_seconds": b / fs, "duration_s": (b - a) / fs,
                     "breathing_score": score, "decision": decision})
    return pd.DataFrame(rows)

def heart_visibility_sqi(band, bad, fs, q=QUALITY_SETTINGS):
    """Heart SQI per 30-s HR window (BCG only): the highest autocorrelation of the cardiac
    envelope (|Hilbert| of the 2-15 Hz band, smoothed 0.15 s) at a lag of 0.4-1.5 s
    (40-150 bpm). A visible heartbeat makes the envelope repeat every beat; noise, or a clean
    signal without a cardiac component, does not. The envelope is detrended (2 s) first, so a
    slow bump cannot fake periodicity. The envelope tolerates the beat-to-beat
    timing jitter that smears the waveform itself. Flagged samples are excluded (gap-aware
    ACF). Synthetic tests: it separates strong from absent heartbeats, but weak and absent
    overlap, so Part 3, Section 5.3 decides whether it is worth using as a gate."""
    env = uniform_filter1d(np.abs(sp.hilbert(band, N=next_fast_len(len(band)))[:len(band)]),
                           int(q["sqi_envelope_smoothing_s"] * fs))
    y, b = resample_with_mask(env, bad, fs, q["sqi_fs"])
    win = int(HR_WINDOW_SECONDS * q["sqi_fs"])
    lag_lo, lag_hi = int(0.4 * q["sqi_fs"]), int(1.5 * q["sqi_fs"]) + 1
    rows = []
    for st in window_starts(len(band) / fs):
        s = int(st * q["sqi_fs"])
        valid = ~b[s:s + win]
        val = np.nan
        if len(valid) == win and valid.mean() >= 0.6:
            acf = masked_acf(detrend_masked(y[s:s + win], valid, q["sqi_fs"]), valid, lag_hi)
            seg = acf[lag_lo:lag_hi]
            val = float(np.nanmax(seg)) if np.isfinite(seg).any() else np.nan
        rows.append({"start_seconds": st, "heart_sqi": val})
    return pd.DataFrame(rows)

# Fix of problem 1.1
def buffered_movement(qres, fs, factor):
    """Movement mask at another factor, with the SAME buffers as compute_quality (fix 1.1)."""
    tr, lab, q = qres["trace"], qres["labels"], qres["params"]
    n = len(lab); t_idx = np.round(tr.time_seconds.to_numpy() * fs).astype(int)
    moving = np.zeros(n, bool)
    for a, b in boolean_runs(((tr.ratio_median > factor) & tr.usable).to_numpy()):   # bug 5
        lo = max(0, t_idx[a] - int((q["movement_pre_s"] + q["sd_window_s"] / 2) * fs))
        hi = min(n, (t_idx[b - 1] if b - 1 < len(t_idx) else n) + int((q["movement_post_s"] + q["sd_window_s"] / 2) * fs))
        moving[lo:hi] = True
    return moving & ((lab == 0) | (lab == 4) | (lab == 5))
# End of fix 1.1

def window_quality_features(qres, starts, window_s, fs, factor_grid=(2, 2.5, 3, 4, 5, 6, 8, 10),
                            n2_grid=(3, 4, 6, 8, 10, 12, 16)):
    """Per HR window: median heart SQI, fraction of time per label, and the fraction of time
    that would be 'movement' under each candidate threshold (for validation in Part 3, Section 5.3)."""
    tr, sqi = qres["trace"], qres["sqi"]
    lab = qres["labels"]
    # Li et al.-comparable windows: entirely inside an in-bed stretch without movement or other
    # artefacts (labels 0 or 5) that lasts >= 5 minutes
    clean = (lab == 0) | (lab == 5)
    clean_run_id = np.zeros(len(lab), dtype=np.int32); clean_run_len = np.zeros(len(lab), dtype=np.int64)
    for k, (a, b) in enumerate(boolean_runs(clean), start=1):
        clean_run_id[a:b] = k; clean_run_len[a:b] = b - a
    clean_cum = clean_run_id
    rows = []
    t_tr = tr.time_seconds.to_numpy()
    sqi_lookup = dict(zip(np.round(sqi.start_seconds, 3), sqi.heart_sqi))
    rm, rd = tr.ratio_median.to_numpy(), tr.ratio_mad.to_numpy()
    move_masks = {k: buffered_movement(qres, fs, k) for k in factor_grid}      # fix 1.1
    for st in starts:
        a, b = np.searchsorted(t_tr, st), np.searchsorted(t_tr, st + window_s)
        la = lab[int(st * fs):int((st + window_s) * fs)]
        r = {"heart_sqi": sqi_lookup.get(round(float(st), 3), np.nan),
             "frac_clip": np.mean(la == 1), "frac_flat": np.mean(la == 2), "frac_empty": np.mean(la == 3),
             "frac_move": np.mean(la == 4)}
        r["frac_weak"] = np.mean(la == 5)
        r["frac_artefact"] = r["frac_clip"] + r["frac_flat"] + r["frac_move"]
        r["out_of_bed"] = r["frac_empty"] > OUT_OF_BED_FRACTION
        r["li_comparable"] = bool(clean_cum is not None and
                                  clean_run_len[int(st * fs)] >= LI_CLEAN_STRETCH_SECONDS * fs and
                                  clean_run_id[int(st * fs)] == clean_run_id[min(len(lab) - 1, int((st + window_s) * fs) - 1)] and
                                  clean_run_id[int(st * fs)] > 0)
        for k in factor_grid:
            r[f"move_med_{k}"] = move_masks[k][int(st * fs):int((st + window_s) * fs)].mean()      # fix 1.1
            for k in n2_grid:
                r[f"move_mad_{k}"] = np.mean(rd[a:b] > k) if b > a else np.nan
        rows.append(r)
    return pd.DataFrame(rows)

def bed_and_movement_metrics(qres, fs):
    """Separate night-level metrics for presence (empty bed) and movement (artefacts)."""
    lab = qres["labels"]
    total_h = len(lab) / fs / 3600
    empty = lab == 3                       # weak-signal time (5) counts as IN bed
    in_bed = ~empty
    move_runs = boolean_runs(lab == 4)
    exit_runs = [r for r in boolean_runs(empty) if (r[1] - r[0]) / fs >= 60]   # bed exits >= 1 min
    in_bed_h = in_bed.sum() / fs / 3600
    return pd.Series({
        "recording_h": total_h,
        "time_in_bed_h": in_bed_h,
        "time_out_of_bed_percent": 100 * empty.mean(),
        "bed_exits_over_1min": len(exit_runs),
        "movement_events": len(move_runs),
        "movement_events_per_h_in_bed": len(move_runs) / in_bed_h if in_bed_h > 0 else np.nan,
        "movement_percent_of_in_bed_time": 100 * (lab == 4).sum() / max(in_bed.sum(), 1),
        "clipping_percent_of_in_bed_time": 100 * (lab == 1).sum() / max(in_bed.sum(), 1),
        "weak_signal_percent_of_in_bed_time": 100 * (lab == 5).sum() / max(in_bed.sum(), 1),
    })

"""Compute quality: 
`compute_quality` labels every sample. 
Clipping: samples at the 16-bit limits ± 1 s. 
Flatline: identical values for at least 0.25 s. 
Empty bed: the 5-s standard deviation of the raw signal below 0.08 x the night's in-bed median 
for at least 10 s (Li et al., 2024), unless breathing is still visible (then 'weak signal, in bed'). 
Movement: the 2-s standard deviation of the 2-15 Hz band above 5 x its local 5-min median, 
plus 2 s before and 3 s after. 

`heart_visibility_sqi` measures, per window, how strongly the cardiac envelope repeats at 40-150 bpm. 
`window_quality_features` turns the labels into fractions per window.

Expected outcome: Typical result on a night: 1-5% movement, a few minutes of empty bed 
at the start and end, almost no clipping. A restless sleeper or a light person on a thick mattress
 can give more movement or 'weak signal' time. 
 That is the signal, not a bug."""
def compute_quality(x, fs, **overrides):
    """Sample-level quality labels for a whole night.

    Returns a dict with:
      labels  : int per sample (0 good, 1 clipping, 2 flatline/missing, 3 empty bed, 4 movement,
                5 weak signal in bed = looked empty, but breathing is still visible)
      mask    : True = do not use (labels 1-4). Weak-signal time is NOT masked: the person is in
                bed, so the HR methods may try, and their own confidence decides.
      empty_runs : one row per stretch that looked empty, with its breathing score and decision
      trace   : DataFrame every 0.5 s with the activity SD (raw, 5 s), the cardiac-band SD
                (2-15 Hz, 2 s), its local reference and the two movement ratios
      sqi     : DataFrame per 30-s HR window with the heart-visibility score
    """
    q = {**QUALITY_SETTINGS, **overrides}
    x = np.asarray(x, dtype=float)
    n = len(x)
    labels = np.zeros(n, dtype=np.int8)

    # 1) missing values and flatlines (stuck sensor, runs of zeros)
    finite = np.isfinite(x)
    same = np.r_[False, np.diff(np.where(finite, x, 0.0)) == 0]
    flat = _runs_at_least(same, int(q["flatline_min_s"] * fs))
    labels[(~finite) | flat] = 2

    # 2) clipping: only the saturated samples, +/- 1 s
    clipped = finite & ((x <= q["clip_low"]) | (x >= q["clip_high"]))
    clip_zone = binary_dilation(clipped, iterations=int(q["clip_buffer_s"] * fs)) if clipped.any() else clipped
    labels[clip_zone & (labels == 0)] = 1

    # 3) empty bed: raw SD (5 s) far below the whole-night median, lasting >= 10 s
    raw_sd = _rolling_sd(np.where(finite, x, np.nanmedian(x)), int(q["empty_window_s"] * fs))
    occupied_level = np.median(raw_sd[labels == 0]) if (labels == 0).any() else np.median(raw_sd)
    empty = _runs_at_least(raw_sd < q["empty_ratio"] * occupied_level, int(q["empty_min_s"] * fs))
    labels[empty & (labels == 0)] = 3
    # 3b) verification: an empty bed has no breathing. If a quiet stretch still shows clear
    #     breathing, the person is in bed with a weak signal (poor contact, edge of the bed).
    empty_runs = verify_empty_bed(x, fs, labels, q)
    for _, r in empty_runs[empty_runs.decision == "weak signal (in bed)"].iterrows():
        a, b = int(r.start_seconds * fs), int(r.stop_seconds * fs)
        labels[a:b][labels[a:b] == 3] = 5

    # 4) movement on the 2-15 Hz band, relative to the LOCAL level
    usable = (labels == 0) | (labels == 5)
    centred = np.where(usable, x - np.median(x[usable]) if usable.any() else 0.0, 0.0)
    sos = butter(4, q["movement_band"], btype="bandpass", fs=fs, output="sos")
    band = sosfiltfilt(sos, centred)
    sd_band = _rolling_sd(band, int(q["sd_window_s"] * fs))
    guard = int(round(FILTER_EDGE_GUARD_SECONDS * fs))                       # bug 5: movement edge guard
    near_bad = maximum_filter1d((~usable).astype(np.uint8), size=2 * guard + 1) > 0 if guard > 0 else ~usable
    step = int(q["sd_step_s"] * fs)
    t_idx = np.arange(0, n, step)
    tr = pd.DataFrame({"time_seconds": t_idx / fs,
                       "activity_sd": raw_sd[t_idx],      # Li et al. SD(i): raw signal, 5 s
                       "sd_band": sd_band[t_idx],         # movement input: 2-15 Hz, 2 s
                       "usable": (~near_bad)[t_idx]})     # bug 5
    sd_for_ref = tr.sd_band.where(tr.usable)                  # clipped / empty time excluded
    win = int(q["local_reference_min"] * 60 / q["sd_step_s"]) | 1
    tr["local_median"] = sd_for_ref.rolling(win, center=True, min_periods=win // 4).median()
    local_mean = sd_for_ref.rolling(win, center=True, min_periods=win // 4).mean()
    tr["local_mad"] = (sd_for_ref - local_mean).abs().rolling(win, center=True, min_periods=win // 4).mean()
    for col in ("local_median", "local_mad"):
        tr[col] = tr[col].ffill().bfill()
    tr["ratio_median"] = tr.sd_band / tr.local_median           # "how many times the local level"
    tr["ratio_mad"] = tr.sd_band / tr.local_mad                 # Li et al. form: SD / MAD
    if q["movement_rule"] == "li_mad":          # [tested, not adopted] Li et al.'s rule (Part 3, Section 5.3)
        moving_tr = ((tr.ratio_mad > q["li_n2"]) & tr.usable).to_numpy() # bug 5
    else:                                       # final: local-median rule
        moving_tr = ((tr.ratio_median > q["movement_factor"]) & tr.usable).to_numpy() # bug 5
    moving = np.zeros(n, dtype=bool)
    for a, b in boolean_runs(moving_tr):
        lo = max(0, t_idx[a] - int((q["movement_pre_s"] + q["sd_window_s"] / 2) * fs))
        hi = min(n, (t_idx[b - 1] if b - 1 < len(t_idx) else n) + int((q["movement_post_s"] + q["sd_window_s"] / 2) * fs))
        moving[lo:hi] = True
    labels[moving & ((labels == 0) | (labels == 5))] = 4

    mask = (labels >= 1) & (labels <= 4)

    # 5) heart visibility per 30-s window
    sqi = heart_visibility_sqi(band, mask, fs, q)
    return {"labels": labels, "mask": mask, "trace": tr, "sqi": sqi, "params": q,
            "band": band, "empty_runs": empty_runs}